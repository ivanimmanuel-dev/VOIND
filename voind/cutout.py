"""Turn an animated GIF of outlined artwork into clean RGBA frames.

Built for drawings with a dark outline over a smooth background that may change
from frame to frame. Each fully composited frame goes through four steps:

1. **Background model.** A smooth cubic surface is fitted to the frame's border
   pixels, then refitted to everything classified as background. This follows
   gradients that a single key colour cannot.
2. **Silhouette.** Pixels much darker than the modelled background form the
   outline. Background is everything reachable from the image edge without
   crossing the outline, so the subject's interior is kept even when it has the
   same colour as the background. Enclosed pockets that match the background
   (the gap under a raised arm, say) are given back to the background.
3. **Soft edge.** Within a few pixels of the silhouette, opacity is estimated
   from how much each pixel darkens or recolours the background, which keeps
   anti-aliasing and coloured fringes without a hard cut.
4. **Unmixing.** Colours are solved for the foreground alone, removing the
   background that bled into them. Artwork drawn semi-transparently over its
   background is restored to full opacity, so a white body comes out white
   rather than tinted.

Every frame keeps the same canvas, cropped once to the union of all
silhouettes, so the subject never jumps or changes scale between frames.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass
class GifInfo:
    size: tuple[int, int]
    n_frames: int
    durations_ms: list[int]
    loop: int | None          # 0 means forever; None means play once
    disposal: list[int]
    transparency: bool


def read_gif(path: str | Path) -> tuple[list[np.ndarray], GifInfo]:
    """Fully composited RGB frames, with timing and disposal as stored.

    Pillow applies each frame's disposal method and partial-frame offsets, so
    every returned frame is what a viewer shows at that moment.
    """
    im = Image.open(path)
    frames, durations, disposal = [], [], []
    has_alpha = False
    for i in range(getattr(im, "n_frames", 1)):
        im.seek(i)
        durations.append(int(im.info.get("duration") or 100))
        disposal.append(int(getattr(im, "disposal_method", 0) or 0))
        has_alpha |= "transparency" in im.info
        frames.append(np.array(im.convert("RGB")))
    loop = im.info.get("loop")
    info = GifInfo(im.size, len(frames), durations, loop, disposal, has_alpha)
    return frames, info


class _Basis:
    """Cubic polynomial basis over normalised image coordinates."""

    def __init__(self, h: int, w: int):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = xx / w, yy / h
        self.shape = (h, w)
        self.X = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v,
                           u ** 3, v ** 3, u * u * v, u * v * v], -1).reshape(-1, 10)

    def fit(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sel = mask.ravel()
        A = self.X[sel]
        out = np.empty((self.X.shape[0], 3), np.float32)
        for c in range(3):
            coef, *_ = np.linalg.lstsq(A, img.reshape(-1, 3)[sel, c], rcond=None)
            out[:, c] = self.X @ coef
        return out.reshape(*self.shape, 3)


@dataclass
class CutParams:
    border: int = 12            # px of the frame edge assumed to be background
    differ: float = 34.0        # colour distance from the background model that marks the subject
    outline_max_luma: float = 120.0
    solid_ratio: float = 0.45   # pixels darker than this fraction of the background are outline
    close_px: int = 7           # bridges hairline gaps in the outline
    shell_px: float = 3.0       # outer rim of the shape whose opacity is measured, not assumed
    band_px: float = 4.0        # soft-edge band outside the silhouette
    dark_floor: float = 0.08    # darkening below this is treated as noise
    chroma_lo: float = 16.0
    chroma_hi: float = 56.0
    speck_floor: float = 0.12


@dataclass
class FrameCut:
    rgba: np.ndarray            # H×W×4 uint8, straight (not premultiplied) alpha
    silhouette: np.ndarray      # H×W bool, fully opaque region
    background: np.ndarray      # H×W×3 float32 model
    pockets_removed: int = 0


def _silhouette(f: np.ndarray, B: np.ndarray, p: CutParams) -> tuple[np.ndarray, np.ndarray, list]:
    """Opaque shape: the largest region the background cannot reach from the edge.

    The barrier is any pixel that is clearly outline (much darker than the
    background) or clearly not background (far from the modelled colour). The
    difference is median-filtered so the GIF's grain does not draw false walls.
    """
    L, Lb = f @ LUMA, B @ LUMA
    dark = (L < p.solid_ratio * Lb) & (L < p.outline_max_luma)
    D = cv2.medianBlur(np.linalg.norm(f - B, axis=2).astype(np.float32), 5)
    far = cv2.medianBlur(D, 5)
    differs = far > p.differ
    k = np.ones((p.close_px, p.close_px), np.uint8)
    barrier = cv2.morphologyEx((dark | differs).astype(np.uint8), cv2.MORPH_CLOSE, k)
    free = (1 - barrier).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    shape = ~(np.isin(lab, list(edge)) & (free > 0))
    # Keep the subject: the largest solid component (plus any nearly as large).
    m, slab, sstats, _ = cv2.connectedComponentsWithStats(shape.astype(np.uint8), connectivity=8)
    if m > 2:
        areas = sstats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.nonzero(areas >= 0.25 * areas.max())[0]
        shape = np.isin(slab, keep)
    pockets = sorted(((stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n)
                      if i not in edge and shape[lab == i].any()), reverse=True)
    return shape, lab, pockets


def estimate_opacity(frames: list[np.ndarray], params: CutParams | None = None, sample: int = 24) -> float:
    """How opaque the artwork was drawn over its background, from its brightest interior.

    Solved per channel as (255 - observed) / (255 - background) wherever the
    background is dark enough in that channel for the ratio to be meaningful.
    Returns 1.0 when the artwork is opaque or the evidence is too thin.
    """
    p = params or CutParams()
    h, w = frames[0].shape[:2]
    basis = _Basis(h, w)
    ratios = []
    for i in np.linspace(0, len(frames) - 1, min(sample, len(frames))).astype(int):
        f = frames[i].astype(np.float32)
        B = _fit_background(f, basis, p)
        core, _, _ = _silhouette(f, B, p)
        inner = cv2.erode(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        inner &= (f @ LUMA) > 140
        if inner.sum() < 200:
            continue
        I, Bi = f[inner], B[inner]
        for c in range(3):
            ok = (255 - Bi[:, c]) > 60
            if ok.sum() > 200:
                ratios.append(np.median((255 - I[ok, c]) / (255 - Bi[ok, c])))
    if len(ratios) < 3:
        return 1.0
    t = float(np.clip(np.median(ratios), 0.0, 0.6))
    return 1.0 - t if t > 0.05 else 1.0


def _fit_background(f: np.ndarray, basis: _Basis, p: CutParams) -> np.ndarray:
    h, w = f.shape[:2]
    seed = np.zeros((h, w), bool)
    b = p.border
    seed[:b] = seed[-b:] = True
    seed[:, :b] = seed[:, -b:] = True
    B = basis.fit(f, seed)
    for _ in range(2):
        core, _, _ = _silhouette(f, B, p)
        far = cv2.erode((~core).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if far.sum() > 500:
            B = basis.fit(f, far)
    return B


def cut_frame(rgb: np.ndarray, opacity: float = 1.0, params: CutParams | None = None,
              basis: _Basis | None = None) -> FrameCut:
    p = params or CutParams()
    f = rgb.astype(np.float32)
    h, w = f.shape[:2]
    basis = basis or _Basis(h, w)
    B = _fit_background(f, basis, p)
    core, lab, pockets = _silhouette(f, B, p)

    # Noise level of the background, for deciding whether a pocket is background.
    D = np.linalg.norm(f - B, axis=2)
    far = cv2.erode((~core).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    d_far = D[far] if far.any() else D.ravel()
    noise = float(np.median(d_far) + 3 * 1.4826 * np.median(np.abs(d_far - np.median(d_far))))
    removed = 0
    for area, k in pockets[1:]:  # the largest enclosed region is the subject's body
        region = lab == k
        if area > 30 and np.median(D[region]) < noise:
            core &= ~region
            removed += 1

    # Opacity in the observed image: the silhouette is drawn at `opacity`;
    # the band outside it darkens or recolours the background by some fraction.
    L, Lb = f @ LUMA, B @ LUMA
    darkening = np.clip((Lb - L) / np.maximum(Lb, 1.0), 0, 1)
    darkening = np.clip((darkening - p.dark_floor) / (1 - p.dark_floor), 0, 1)
    chroma = np.linalg.norm((f - B) - ((L - Lb)[..., None] * np.ones(3, np.float32)), axis=2)
    recolour = np.clip((chroma - p.chroma_lo) / (p.chroma_hi - p.chroma_lo), 0, 1)
    dist = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    falloff = np.clip(1.0 - (dist - 1.0) / p.band_px, 0, 1)
    band_alpha = np.maximum(darkening, recolour) * falloff
    # Grain produces isolated specks of apparent opacity; a median keeps edges and drops specks.
    band_alpha = cv2.medianBlur((band_alpha * 255).astype(np.uint8), 3).astype(np.float32) / 255.0
    band_alpha = np.where(band_alpha < p.speck_floor, 0.0, band_alpha) * opacity
    # The outer rim of the shape holds soft shadow as well as outline. Only the
    # outline proper is opaque there; the rest gets the opacity it shows.
    depth = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 3)
    solid = (L < p.solid_ratio * Lb) & (L < p.outline_max_luma)
    rim = core & (depth <= p.shell_px) & ~solid
    rim_alpha = np.maximum(darkening, recolour) * opacity
    a_obs = np.where(core, opacity, np.where(dist <= p.band_px + 1, band_alpha, 0.0)).astype(np.float32)
    a_obs = np.where(rim, np.maximum(rim_alpha, 0.0), a_obs).astype(np.float32)

    # Unmix: observed = a_obs * colour + (1 - a_obs) * background.
    a3 = a_obs[..., None]
    colour = np.where(a3 > 0.02, (f - (1.0 - a3) * B) / np.maximum(a3, 0.02), 0.0)
    colour = np.clip(colour, 0, 255)
    alpha = np.clip(a_obs / opacity, 0, 1)
    rgba = np.dstack([colour, alpha * 255.0]).round().astype(np.uint8)
    rgba[alpha <= 0.004, :3] = 0
    return FrameCut(rgba, core, B, removed)


@dataclass
class Animation:
    """RGBA frames on one shared canvas, with per-frame durations in ms."""

    frames: np.ndarray                     # N×H×W×4 uint8, straight alpha
    durations_ms: np.ndarray               # N int
    loop: int = 0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.durations_ms = np.asarray(self.durations_ms, np.int64)
        self._ends = np.cumsum(self.durations_ms)

    @property
    def size(self) -> tuple[int, int]:
        return self.frames.shape[2], self.frames.shape[1]

    @property
    def period_ms(self) -> int:
        return int(self._ends[-1])

    def index_at(self, t_seconds: float) -> int:
        """Frame shown ``t_seconds`` after the animation started.

        Driven by elapsed time and the stored durations, so playback speed does
        not depend on how fast camera frames are processed.
        """
        ms = t_seconds * 1000.0
        if ms < 0:
            return 0
        if self.loop is None and ms >= self.period_ms:
            return len(self.frames) - 1
        ms = ms % self.period_ms
        return int(np.searchsorted(self._ends, ms, side="right"))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, frames=self.frames, durations_ms=self.durations_ms,
                            loop=np.array(-1 if self.loop is None else self.loop),
                            meta=np.array(json.dumps(self.meta)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Animation":
        with np.load(path, allow_pickle=False) as z:
            loop = int(z["loop"])
            return cls(z["frames"], z["durations_ms"], None if loop < 0 else loop, json.loads(str(z["meta"])))


def union_crop(silhouettes: list[np.ndarray], alphas: list[np.ndarray], margin: int = 8) -> tuple[int, int, int, int]:
    """One crop box (x0, y0, x1, y1) that contains every frame's visible pixels."""
    any_alpha = np.zeros_like(alphas[0], bool)
    for a in alphas:
        any_alpha |= a > 0
    ys, xs = np.nonzero(any_alpha)
    h, w = any_alpha.shape
    return (max(0, xs.min() - margin), max(0, ys.min() - margin),
            min(w, xs.max() + 1 + margin), min(h, ys.max() + 1 + margin))


@dataclass
class QualityReport:
    n_frames: int
    period_ms: int
    canvas: tuple[int, int]
    opacity: float
    area_min: int
    area_max: int
    worst_step: float           # largest silhouette change between consecutive frames (1 - IoU)
    suspect_frames: list[int]
    pockets_removed: int

    def lines(self) -> list[str]:
        return [
            f"frames            {self.n_frames}",
            f"loop length       {self.period_ms} ms",
            f"canvas            {self.canvas[0]}x{self.canvas[1]}",
            f"drawn opacity     {self.opacity:.2f}",
            f"silhouette area   {self.area_min} to {self.area_max} px",
            f"largest change    {self.worst_step:.1%} between consecutive frames",
            f"pockets removed   {self.pockets_removed}",
            "suspect frames    " + (", ".join(map(str, self.suspect_frames)) or "none"),
        ]


def quality(silhouettes: list[np.ndarray], durations, canvas, opacity, pockets: int) -> QualityReport:
    areas = np.array([s.sum() for s in silhouettes])
    steps = []
    for a, b in zip(silhouettes, silhouettes[1:] + silhouettes[:1]):
        inter, union = np.logical_and(a, b).sum(), np.logical_or(a, b).sum()
        steps.append(1.0 - inter / max(union, 1))
    steps = np.array(steps)
    # A frame is suspect when its area departs from its neighbours' by >12 %,
    # or when it differs from both neighbours far more than motion usually does.
    med = np.median(steps)
    suspect = []
    n = len(areas)
    for i in range(n):
        nb = np.median([areas[(i - 1) % n], areas[(i + 1) % n]])
        jump = steps[i - 1] > 3 * med + 0.05 and steps[i] > 3 * med + 0.05
        if abs(areas[i] - nb) > 0.12 * nb or jump:
            suspect.append(i)
    return QualityReport(n, int(np.sum(durations)), canvas, opacity, int(areas.min()), int(areas.max()),
                         float(steps.max()), suspect, pockets)


def checkerboard(h: int, w: int, cell: int = 10) -> np.ndarray:
    c = ((np.indices((h, w)) // cell).sum(0) % 2).astype(np.float32)
    return np.dstack([c * 56 + 152] * 3)


def over(rgba: np.ndarray, background: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return (rgba[..., :3].astype(np.float32) * a + background * (1 - a)).round().clip(0, 255).astype(np.uint8)


def prepare(gif_path: str | Path, out_dir: str | Path, params: CutParams | None = None,
            progress=None) -> tuple[Animation, QualityReport, dict]:
    """Cut out every frame of ``gif_path`` and write the animation and previews to ``out_dir``.

    The GIF itself is only read. Writes ``animation.npz``, ``preview.gif``
    (checkerboard, original timing), ``preview_sheet.png`` and ``report.txt``.
    """
    gif_path, out_dir = Path(gif_path), Path(out_dir)
    p = params or CutParams()
    frames, info = read_gif(gif_path)
    opacity = estimate_opacity(frames, p)
    basis = _Basis(*frames[0].shape[:2])
    cuts = []
    for i, fr in enumerate(frames):
        cuts.append(cut_frame(fr, opacity, p, basis))
        if progress:
            progress(i + 1, len(frames))
    x0, y0, x1, y1 = union_crop([c.silhouette for c in cuts], [c.rgba[..., 3] for c in cuts])
    stack = np.stack([c.rgba[y0:y1, x0:x1] for c in cuts])
    sil = [c.silhouette[y0:y1, x0:x1] for c in cuts]
    meta = {"source": gif_path.name, "source_size": list(info.size), "crop": [int(x0), int(y0), int(x1), int(y1)],
            "opacity": round(opacity, 3), "disposal": sorted(set(info.disposal))}
    anim = Animation(stack, info.durations_ms, info.loop if info.loop is not None else None, meta)
    report = quality(sil, info.durations_ms, anim.size, opacity, sum(c.pockets_removed for c in cuts))

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"animation": anim.save(out_dir / "animation.npz")}
    h, w = stack.shape[1:3]
    board = checkerboard(h, w)
    previews = [Image.fromarray(over(fr, board)) for fr in stack]
    previews[0].save(out_dir / "preview.gif", save_all=True, append_images=previews[1:],
                     duration=list(map(int, info.durations_ms)), loop=0, disposal=1, optimize=False)
    paths["preview"] = out_dir / "preview.gif"
    paths["sheet"] = _sheet(frames, stack, report.suspect_frames, out_dir / "preview_sheet.png", (x0, y0, x1, y1))
    report_path = out_dir / "report.txt"
    report_path.write_text("\n".join([f"source            {gif_path.name}",
                                      f"source size       {info.size[0]}x{info.size[1]}",
                                      f"disposal methods  {meta['disposal']}",
                                      f"loop              {'forever' if info.loop == 0 else info.loop}"]
                                     + report.lines()) + "\n", encoding="utf-8")
    paths["report"] = report_path
    return anim, report, paths


def _sheet(originals, stack, suspect, path: Path, crop, cols: int = 8, rows: int = 4) -> Path:
    """Original over cutout for evenly spaced frames (plus any suspect frames)."""
    x0, y0, x1, y1 = crop
    n = len(stack)
    picks = sorted(set(np.linspace(0, n - 1, cols * rows - min(len(suspect), 8)).astype(int)) | set(suspect[:8]))
    h, w = stack.shape[1:3]
    board = checkerboard(h, w)
    tile_h = 2 * h + 6
    sheet = np.full((rows * tile_h + (len(picks) > cols * rows) * tile_h, cols * (w + 6), 3), 24, np.uint8)
    for k, i in enumerate(picks):
        r, c = divmod(k, cols)
        if r * tile_h + tile_h > sheet.shape[0]:
            break
        y, x = r * tile_h, c * (w + 6)
        sheet[y:y + h, x:x + w] = originals[i][y0:y1, x0:x1]
        sheet[y + h:y + 2 * h, x:x + w] = over(stack[i], board)
        colour = (255, 80, 80) if i in suspect else (255, 255, 255)
        cv2.putText(sheet, str(i), (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    Image.fromarray(sheet).save(path)
    return path
