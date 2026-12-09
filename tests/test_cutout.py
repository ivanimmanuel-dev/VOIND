"""Cutting an outlined animation out of a changing background."""

import hashlib

import cv2
import numpy as np
import pytest
from PIL import Image

from voind.cli import _slug
from voind.cutout import Animation, prepare, read_gif

W, H = 240, 180
BACKGROUNDS = [((120, 60, 200), (60, 20, 120)),     # purple gradient
               ((250, 248, 244), (236, 232, 226)),  # near white: white body on white
               ((240, 140, 40), (200, 90, 20)),     # orange
               ((20, 30, 70), (40, 60, 120)),       # navy
               ((230, 220, 180), (200, 190, 150))]  # beige


def _frame(i: int):
    """A white blob with a dark outline and a waving arm, drawn at 75 % over a gradient."""
    top, bottom = (np.array(c, np.float32) for c in BACKGROUNDS[i % len(BACKGROUNDS)])
    t = np.linspace(0, 1, H)[:, None, None]
    bg = np.broadcast_to(top + (bottom - top) * t, (H, W, 3)).astype(np.float32)
    art = np.zeros((H, W, 3), np.float32)
    mask = np.zeros((H, W), np.uint8)
    cx = 120 + 6 * np.sin(i)
    cv2.ellipse(mask, (int(cx), 95), (55, 45), 0, 0, 360, 255, -1, cv2.LINE_AA)
    arm_end = (int(cx + 70), int(70 - 25 * np.cos(i)))
    cv2.line(mask, (int(cx + 40), 85), arm_end, 255, 14, cv2.LINE_AA)
    art[:] = 255
    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    art[outline > 0] = 15
    a = mask.astype(np.float32)[..., None] / 255 * 0.75
    img = art * a + bg * (1 - a)
    return np.clip(img, 0, 255).astype(np.uint8), mask > 127


@pytest.fixture(scope="module")
def gif(tmp_path_factory):
    folder = tmp_path_factory.mktemp("gif")
    frames, masks = zip(*[_frame(i) for i in range(10)])
    pics = [Image.fromarray(f).quantize(256, dither=Image.Dither.NONE) for f in frames]
    path = folder / "blob.gif"
    pics[0].save(path, save_all=True, append_images=pics[1:], duration=[40, 40, 60, 40, 40, 80, 40, 40, 40, 40],
                 loop=0, disposal=1)
    return path, masks


def test_reads_every_frame_with_its_timing(gif):
    path, _ = gif
    frames, info = read_gif(path)
    assert len(frames) == info.n_frames == 10
    assert info.size == (W, H)
    assert info.durations_ms == [40, 40, 60, 40, 40, 80, 40, 40, 40, 40]
    assert info.loop == 0


@pytest.fixture(scope="module")
def prepared(gif, tmp_path_factory):
    path, masks = gif
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path_factory.mktemp("out")
    anim, report, paths = prepare(path, out)
    return anim, report, paths, masks, before, path


def test_the_source_gif_is_left_untouched(prepared):
    *_, before, path = prepared
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_silhouettes_match_the_drawing_on_every_background(prepared):
    anim, report, paths, masks, *_ = prepared
    x0, y0, x1, y1 = anim.meta["crop"]
    for i, (frame, truth) in enumerate(zip(anim.frames, masks)):
        cut = frame[..., 3] > 127
        truth = truth[y0:y1, x0:x1]
        iou = (cut & truth).sum() / (cut | truth).sum()
        assert iou > 0.93, f"frame {i} (background {BACKGROUNDS[i % 5]}): IoU {iou:.3f}"
    assert not report.suspect_frames


def test_white_body_comes_out_white_and_opaque(prepared):
    anim, *_ = prepared
    assert anim.meta["opacity"] == pytest.approx(0.75, abs=0.03)
    for frame in anim.frames:
        inner = cv2.erode((frame[..., 3] > 250).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        assert inner.sum() > 1000
        assert frame[inner][:, :3].mean() > 240          # no tint from the background behind it
        assert frame[..., 3][0, 0] == 0                  # corners are background


def test_one_canvas_for_every_frame(prepared):
    anim, *_ = prepared
    assert anim.frames.ndim == 4 and anim.frames.shape[0] == 10
    assert anim.frames.shape[-1] == 4


def test_timing_and_loop_survive_saving(prepared, tmp_path):
    anim, report, paths, *_ = prepared
    back = Animation.load(paths["animation"])
    assert back.durations_ms.tolist() == [40, 40, 60, 40, 40, 80, 40, 40, 40, 40]
    assert back.loop == 0 and back.period_ms == 460
    assert np.array_equal(back.frames, anim.frames)
    preview = Image.open(paths["preview"])
    assert preview.n_frames == 10
    durations = []
    for k in range(preview.n_frames):
        preview.seek(k)
        durations.append(preview.info["duration"])
    assert durations == [40, 40, 60, 40, 40, 80, 40, 40, 40, 40]
    assert paths["sheet"].exists() and paths["report"].exists()


def test_frame_choice_comes_from_elapsed_time():
    anim = Animation(np.zeros((3, 2, 2, 4), np.uint8), [100, 200, 100], 0)
    assert [anim.index_at(t) for t in (0, 0.099, 0.1, 0.299, 0.3, 0.399, 0.4)] == [0, 0, 1, 1, 2, 2, 0]
    once = Animation(np.zeros((3, 2, 2, 4), np.uint8), [100, 200, 100], None)
    assert once.index_at(5.0) == 2 and once.index_at(-1) == 0


def test_output_folder_is_named_after_the_gif():
    assert _slug("Party Parrot ( GIF )") == "party_parrot"
    assert _slug("my-loop.final") == "my_loop_final"
