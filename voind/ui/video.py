"""The main image surface and the tracking-quality timeline."""

from __future__ import annotations

import tkinter as tk
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import theme as T
from . import widgets as W

RADIUS = 18


@lru_cache(maxsize=64)
def _pill(text: str, colour: str) -> Image.Image:
    s = 2
    font = T.pil_font(14 * s, "semibold")
    tw = int(font.getlength(text))
    w, h = tw + 44 * s, 32 * s
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), h // 2, fill=(12, 12, 14, 190))
    r = 4 * s
    cx, cy = 16 * s, h // 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*T.hex_rgb(colour), 255))
    d.text((28 * s, h // 2), text, font=font, fill=(245, 245, 247, 255), anchor="lm")
    return img.resize((w // s, h // s), Image.LANCZOS)


def _wrap(text: str, font, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if font.getlength(trial) <= width:
            line = trial
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


@lru_cache(maxsize=64)
def _note(title: str, body: str, colour: str, max_w: int) -> Image.Image:
    s = 2
    tf, bf = T.pil_font(16 * s, "semibold"), T.pil_font(14 * s)
    inner = (max_w - 36) * s
    lines = _wrap(body, bf, inner)[:3]
    lh = 21 * s
    w = int(min(inner, max([tf.getlength(title) + 18 * s] + [bf.getlength(l) for l in lines]))) + 36 * s
    h = (16 + 22 + 6) * s + lh * len(lines) + 10 * s
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 14 * s, fill=(12, 12, 14, 205))
    d.rounded_rectangle((0, 0, 4 * s, h - 1), 2 * s, fill=(*T.hex_rgb(colour), 255))
    d.text((18 * s, 14 * s), title, font=tf, fill=(*T.hex_rgb(colour), 255))
    y = (14 + 27) * s
    for line in lines:
        d.text((18 * s, y), line, font=bf, fill=(220, 220, 226, 255))
        y += lh
    return img.resize((w // s, h // s), Image.LANCZOS)


class VideoView(tk.Canvas):
    def __init__(self, parent, bg: str = T.SURFACE):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, width=640, height=400)
        self.parent_bg = bg
        self._state = None
        self._photo = None
        self.bind("<Configure>", lambda _e: self._redraw())

    def show(self, bgr: np.ndarray, ring: str | None = None, pill: tuple[str, str] | None = None,
             note: tuple[str, str, str] | None = None):
        self._state = ("image", bgr, ring, pill, note)
        self._redraw()

    def empty(self, icon: str, title: str, subtitle: str):
        self._state = ("empty", icon, title, subtitle)
        self._redraw()

    def _redraw(self):
        cw, ch = self.winfo_width(), self.winfo_height()
        self.delete("all")
        if self._state is None or cw < 20 or ch < 20:
            return
        if self._state[0] == "empty":
            _, icon, title, subtitle = self._state
            self._photo = T.rounded_photo(cw, ch, RADIUS, T.CARD, self.parent_bg)
            self.create_image(0, 0, anchor="nw", image=self._photo)
            self._disc = T.circle_photo(76, T.RAISED, T.CARD)
            self.create_image(cw / 2 - 38, ch / 2 - 74, anchor="nw", image=self._disc)
            self.create_text(cw / 2, ch / 2 - 36, text=T.ICON.get(icon, icon), font=W.F.icon_xl, fill=T.TEXT2)
            self.create_text(cw / 2, ch / 2 + 22, text=title, font=W.F.heading, fill=T.TEXT)
            self.create_text(cw / 2, ch / 2 + 40, text=subtitle, font=W.F.body, fill=T.TEXT3, anchor="n",
                             width=min(420, cw - 40), justify="center")
            return

        _, bgr, ring, pill, note = self._state
        h, w = bgr.shape[:2]
        scale = min(cw / w, ch / h)
        size = (max(2, int(w * scale)), max(2, int(h * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=interp), cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(rgb).convert("RGBA")
        if pill:
            frame.alpha_composite(_pill(*pill), (14, 14))
        if note:
            img = _note(*note, max_w=min(480, size[0] - 28))
            frame.alpha_composite(img, (14, max(0, size[1] - img.height - 14)))
        out = Image.new("RGBA", size, (*T.hex_rgb(self.parent_bg), 255))
        out.paste(frame, (0, 0), T.rounded_pil(size[0], size[1], RADIUS, "#ffffff", None))
        if ring:
            out.alpha_composite(T.rounded_pil(size[0], size[1], RADIUS, None, None, ring, 2))
        self._photo = T.Photo(out)
        self.create_image((cw - size[0]) // 2, (ch - size[1]) // 2, anchor="nw", image=self._photo)


SEVERITY = {"TRACKING": 0, "INITIALIZING": 1, "DEGRADED": 2, "RECOVERING": 2, "LOST": 3}
SEV_COLOUR = [T.GREEN, T.GREY, T.ORANGE, T.RED]


class Timeline(tk.Canvas):
    """Inlier ratio as a soft area chart over a rounded state band.

    Long sessions are binned per pixel column and each column shows its worst
    state, so a one-frame loss stays visible at any zoom.
    """

    def __init__(self, parent, bg: str = T.CARD, height: int = 70, on_seek=None):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, height=height,
                         cursor="hand2" if on_seek else "arrow")
        self.parent_bg, self.on_seek = bg, on_seek
        self.states, self.ratios = [], []
        self.cursor, self.highlight = None, None
        self._base_key = None
        self.bind("<Configure>", lambda _e: self.redraw(force=True))
        if on_seek:
            self.bind("<Button-1>", self._click)
            self.bind("<B1-Motion>", self._click)

    def set_data(self, states, ratios):
        self.states, self.ratios = list(states), list(ratios)
        self.redraw(force=True)

    def set_cursor(self, pos, highlight=None):
        changed = highlight != self.highlight
        self.cursor, self.highlight = pos, highlight
        self.redraw(force=changed)

    def _click(self, e):
        n = len(self.states)
        if n and self.on_seek:
            self.on_seek(int(np.clip(e.x / max(self.winfo_width(), 1) * n, 0, n - 1)))

    def _render_base(self, W_: int, H: int) -> Image.Image:
        s = 2
        img = Image.new("RGBA", (W_ * s, H * s), (*T.hex_rgb(self.parent_bg), 255))
        d = ImageDraw.Draw(img)
        top, bottom = 4 * s, (H - 18) * s
        for frac in (0.0, 0.5, 1.0):
            y = bottom - frac * (bottom - top)
            d.line((0, y, W_ * s, y), fill=(*T.hex_rgb(T.LINE), 255), width=1)
        n = len(self.states)
        band = Image.new("RGBA", (W_, 8), (*T.hex_rgb(T.RAISED), 255))
        if n:
            cols = min(W_, n)
            edges = np.linspace(0, n, cols + 1).astype(int)
            starts = np.unique(edges[:-1])
            bounds = list(starts) + [n]
            sev = np.array([SEVERITY.get(x, 1) for x in self.states])
            worst = np.maximum.reduceat(sev, starts)
            bd = ImageDraw.Draw(band)
            for k, st in enumerate(starts):
                x0, x1 = st / n * W_, bounds[k + 1] / n * W_
                bd.rectangle((x0, 0, max(x1, x0 + 1), 8), fill=(*T.hex_rgb(SEV_COLOUR[worst[k]]), 255))

            ratios = np.array([np.nan if r is None else r for r in self.ratios], float)
            valid = np.isfinite(ratios)
            sums = np.add.reduceat(np.where(valid, ratios, 0.0), starts)
            counts = np.add.reduceat(valid.astype(int), starts)
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            run = []
            cyan = T.hex_rgb(T.CYAN)

            def flush(run):
                if len(run) >= 2:
                    ld.polygon(run + [(run[-1][0], bottom), (run[0][0], bottom)], fill=(*cyan, 20))
                    ld.line(run, fill=(*cyan, 255), width=3, joint="curve")

            for k, st in enumerate(starts):
                if counts[k]:
                    x = (st + bounds[k + 1]) / 2 / n * W_ * s
                    run.append((x, bottom - (sums[k] / counts[k]) * (bottom - top)))
                else:
                    flush(run)
                    run = []
            flush(run)
            if self.highlight is not None:
                a, b = self.highlight
                ld.rectangle((a / n * W_ * s, 0, (b + 1) / n * W_ * s, H * s), fill=(255, 255, 255, 18))
            img = Image.alpha_composite(img, layer)
        img = img.resize((W_, H), Image.LANCZOS)
        mask = T.rounded_pil(W_, 8, 4, "#ffffff", None).getchannel("A")
        img.paste(band, (0, H - 10), mask)
        return img

    def redraw(self, force: bool = False):
        W_, H = self.winfo_width(), self.winfo_height()
        if W_ < 10:
            return
        key = (W_, H, len(self.states), self.highlight)
        if force or key != self._base_key:
            self._base_key = key
            self._base = T.Photo(self._render_base(W_, H))
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._base)
        if not self.states:
            self.create_text(W_ / 2, (H - 14) / 2, text="Timeline fills in as frames arrive",
                             fill=T.TEXT3, font=W.F.small)
            return
        if self.cursor is not None:
            x = (self.cursor + 0.5) / len(self.states) * W_
            self.create_line(x, 0, x, H, fill=T.TEXT, width=1)
            self._knob = T.circle_photo(10, T.TEXT)
            self.create_image(x - 5, H - 11, anchor="nw", image=self._knob)
