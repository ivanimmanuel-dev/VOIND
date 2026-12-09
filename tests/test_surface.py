"""Surface selection, planar tracking, loss and reacquisition, compositing and recording."""

import queue
import time

import cv2
import numpy as np
import pytest

from voind.capture import VideoSource
from voind.clip import ClipRecorder
from voind.compositor import Fader, Sprite, composite_premultiplied, placement, render, alignment_grid
from voind.cutout import Animation
from voind.scene import DECOY, POSTER, SurfaceScene, make_wall
from voind.surface import (LOCKING, LOST, NO_SURFACE, REACQUIRING, TRACKING, CornerSelection, SurfaceParams,
                           SurfaceTracker, TargetError, build_target, check_corners, check_homography, check_quad,
                           display_to_image, fit_rect, image_to_display, scale_homography,
                           signed_area)
from voind.surface_worker import SurfaceWorker, proc_gray

SIZE = (640, 360)
SELECT = 30


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def corner_error(a, b):
    return float(np.max(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)))


# --- corner selection ---------------------------------------------------------------

SQUARE = [(100, 80), (300, 90), (310, 260), (90, 250)]


def test_corners_in_any_click_order_give_one_clockwise_outline():
    expected = np.array(SQUARE, np.float32)
    for order in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        check = check_corners([SQUARE[i] for i in order], SIZE)
        assert check.ok, check.reason
        assert np.allclose(check.quad, expected)
        assert signed_area(check.quad) > 0          # clockwise on screen


@pytest.mark.parametrize("points, fragment", [
    (SQUARE[:3], "3 of 4"),
    ([(100, 80), (300, 90), (310, 260), (200, 150)], "inside"),           # one point inside the others
    ([(100, 80), (300, 90), (310, 260), (700, 250)], "inside the picture"),
    ([(100, 80), (104, 82), (310, 260), (90, 250)], "on top of each other"),
    ([(100, 80), (130, 80), (130, 100), (100, 100)], "too small"),
    ([(60, 200), (600, 197), (600, 211), (60, 214)], "thin"),
    ([(100, 80), (np.nan, 90), (310, 260), (90, 250)], "no valid position"),
])
def test_bad_corner_sets_are_refused_with_a_reason(points, fragment):
    check = check_corners(points, SIZE)
    assert not check.ok
    assert fragment in check.reason


def test_selection_add_undo_and_drag():
    sel = CornerSelection()
    for p in SQUARE:
        assert sel.add(*p)
    assert sel.complete and not sel.add(5, 5)
    assert sel.handle_at(303, 92, radius=6) == 1
    assert sel.handle_at(200, 200, radius=6) is None
    sel.move(1, 320, 95)
    assert sel.points[1] == (320.0, 95.0)
    sel.undo()
    assert len(sel.points) == 3 and not sel.complete
    sel.clear()
    assert sel.points == []


# --- display mapping ------------------------------------------------------------------

@pytest.mark.parametrize("image, view", [((1280, 720), (1000, 900)),   # letterboxed top and bottom
                                         ((1280, 720), (1600, 600)),   # pillarboxed left and right
                                         ((640, 480), (640, 480)),     # exact
                                         ((1920, 1080), (333, 187))])  # odd scale
def test_display_and_image_coordinates_round_trip(image, view):
    rng = np.random.default_rng(1)
    for u, v in rng.uniform([0, 0], [image[0] - 1, image[1] - 1], (50, 2)):
        x, y = image_to_display(u, v, image, view)
        back = display_to_image(x, y, image, view)
        assert back is not None
        assert abs(back[0] - u) < 1e-6 and abs(back[1] - v) < 1e-6


def test_clicks_in_the_letterbox_are_ignored_or_clamped():
    image, view = (1280, 720), (1000, 900)
    _, ox, oy, dw, dh = fit_rect(image, view)
    assert oy > 0 and ox == 0
    assert display_to_image(500, oy / 2, image, view) is None
    assert display_to_image(500, oy / 2, image, view, clamp=True)[1] == 0.0
    corner = display_to_image(ox + dw, oy + dh, image, view)
    assert corner == (image[0] - 1, image[1] - 1)


def test_fit_rect_keeps_the_aspect_ratio():
    scale, ox, oy, dw, dh = fit_rect((1280, 720), (900, 900))
    assert abs(dw / dh - 1280 / 720) < 0.01
    assert dw == 900 and ox == 0 and oy == (900 - dh) // 2


def test_scaled_homography_maps_scaled_points():
    H = np.array([[1.1, 0.05, 12], [-0.03, 0.95, 7], [1e-4, 2e-4, 1]])
    pts = np.array([[10.0, 20.0], [300, 200], [600, 50]])
    small = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    big = cv2.perspectiveTransform((pts * 2).reshape(-1, 1, 2), scale_homography(H, 2.0)).reshape(-1, 2)
    assert np.allclose(big, small * 2)


# --- geometry checks --------------------------------------------------------------------

REF_QUAD = np.array([[200, 60], [440, 60], [440, 300], [200, 300]], np.float32)


@pytest.mark.parametrize("H, fragment", [
    (None, "no valid"),
    (np.full((3, 3), np.nan), "no valid"),
    (np.diag([-1.0, 1.0, 1.0]), "mirrors"),
    (np.array([[1, 0, 0], [0, 1, 0], [-0.01, 0, 1.0]]), "behind the camera"),
    (np.array([[1, 1, 0], [1, 1 + 1e-9, 0], [0, 0, 1.0]]), "degenerate"),
])
def test_degenerate_homographies_are_rejected(H, fragment):
    assert fragment in check_homography(H, REF_QUAD)


def test_a_plain_homography_passes():
    assert check_homography(np.eye(3), REF_QUAD) == ""


@pytest.mark.parametrize("quad, fragment", [
    (REF_QUAD[::-1], "flipped"),
    (REF_QUAD[[0, 2, 1, 3]], "flipped"),                                   # bowtie
    (np.array([[200, 60], [440, 60], [260, 120], [200, 300]], np.float32), "convex"),
    (REF_QUAD * 0.1, "size"),
    (REF_QUAD + [3000, 0], "far outside"),
    (REF_QUAD + [560, 0], "out of frame"),
    (np.array([[200, 60], [440, 60], [440, 300], [np.nan, 300]], np.float32), "no valid"),
    (np.array([[100, 150], [500, 110], [520, 150], [500, 190]], np.float32), "skewed"),
])
def test_implausible_outlines_are_rejected(quad, fragment):
    assert fragment in check_quad(quad, SIZE, signed_area(REF_QUAD), SurfaceParams())


def test_outline_checks_catch_jumps_and_sudden_scaling():
    p, area = SurfaceParams(), signed_area(REF_QUAD)
    assert check_quad(REF_QUAD + [3, 2], SIZE, area, p, prev=REF_QUAD) == ""
    assert "jump" in check_quad(REF_QUAD + [180, 0], SIZE, area, p, prev=REF_QUAD)
    centre = REF_QUAD.mean(0)
    grown = (REF_QUAD - centre) * 1.5 + centre
    assert "size" in check_quad(grown, SIZE, area, p, prev=REF_QUAD)


# --- targets ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scene():
    return SurfaceScene(*SIZE)


@pytest.fixture(scope="module")
def target(scene):
    f = scene.frame(SELECT)
    return build_target(gray(f.image), f.quad)


def test_target_features_stay_inside_the_selection(target):
    inside = [cv2.pointPolygonTest(target.quad.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0
              for x, y in target.keypoints]
    assert all(inside)
    assert target.cells == 16


def test_blank_and_lopsided_surfaces_are_explained(scene):
    img = gray(scene.frame(SELECT).image)
    wall = np.array([[20, 120], [120, 120], [120, 260], [20, 260]], np.float32)
    with pytest.raises(TargetError, match="distinct details"):
        build_target(img, wall)
    flat = img.copy()
    flat[:, :] = 128
    flat[100:150, 210:260] = img[100:150, 210:260]   # all the detail in one corner of the outline
    with pytest.raises(TargetError, match="bunched"):
        build_target(flat, np.array([[205, 95], [430, 95], [430, 330], [205, 330]], np.float32))


# --- tracking a known perspective motion -------------------------------------------------------

@pytest.fixture(scope="module")
def run(scene, target):
    """Track the whole scripted clip once; every test below reads from this run."""
    tracker = SurfaceTracker(target, image_size=SIZE)
    rows = []
    for f in scene.frames(SELECT + 1):
        r = tracker.process(gray(f.image))
        err = corner_error(r.quad, f.quad) if r.visible else None
        rows.append((f, r, err))
    return rows


def test_follows_pan_tilt_and_distance_changes_closely(run):
    errs = [e for f, r, e in run if f.phase in ("still", "pan and turn", "tilt", "closer", "farther")
            and e is not None]
    hidden = [f.t for f, r, e in run if f.phase in ("pan and turn", "tilt", "closer", "farther") and not r.visible]
    assert not hidden
    assert np.median(errs) < 1.0
    assert max(errs) < 3.0


def test_covering_the_surface_hides_the_effect_after_the_grace_period(run):
    p = SurfaceParams()
    covered = [(f, r) for f, r, e in run if f.covered]
    hidden_from = next(i for i, (f, r) in enumerate(covered) if r.state == LOST)
    assert hidden_from <= p.grace_frames + 1
    assert all(not r.visible for f, r in covered[hidden_from:-2])


def test_never_attaches_to_a_different_poster(run):
    on_decoy = []
    for f, r, e in run:
        if r.visible:
            decoy = cv2.perspectiveTransform(DECOY.reshape(-1, 1, 2).astype(np.float64), f.H).reshape(4, 2)
            if corner_error(r.quad, decoy) < e:
                on_decoy.append(f.t)
    assert not on_decoy
    decoy_only = [r for f, r, e in run if f.phase == "other poster" and f.t < 14.0]
    assert decoy_only and all(not r.visible for r in decoy_only)


def test_reacquires_only_after_consistent_evidence(run):
    p = SurfaceParams()
    seq = [r.state for f, r, e in run]
    for i in range(1, len(seq)):
        if seq[i] == TRACKING and seq[i - 1] in (LOST, REACQUIRING):
            confirming = 0
            j = i - 1
            while j >= 0 and seq[j] == REACQUIRING:
                confirming += 1
                j -= 1
            assert confirming >= p.confirm_frames - 1
    back = [e for f, r, e in run if f.phase == "back"]
    assert all(e is not None and e < 2.0 for e in back)


def test_states_never_flicker(run):
    shown = [r.visible for f, r, e in run]
    flips = sum(a != b for a, b in zip(shown, shown[1:]))
    assert flips <= 6   # in, out under the hand, back, out when turning away, back


def test_two_identical_copies_are_refused_as_ambiguous(target):
    wall = make_wall()
    x0, y0 = POSTER[0].astype(int)
    x1, y1 = POSTER[2].astype(int)
    poster = wall[y0:y1, x0:x1]
    canvas = np.full((900, 1700, 3), 190, np.uint8)
    canvas[80:80 + poster.shape[0], 120:120 + poster.shape[1]] = poster
    canvas[80:80 + poster.shape[0], 980:980 + poster.shape[1]] = poster
    frame = gray(cv2.resize(canvas, SIZE, interpolation=cv2.INTER_AREA))
    tracker = SurfaceTracker(target, image_size=SIZE)
    results = [tracker.process(frame) for _ in range(8)]
    assert all(not r.visible for r in results)
    assert any("equally well" in r.reason for r in results)


def test_new_selection_and_clearing_reset_cleanly(scene, target, run):
    tracker = SurfaceTracker(target, image_size=SIZE)
    for f in scene.frames(SELECT + 1, SELECT + 8):
        r = tracker.process(gray(f.image))
    assert r.state == TRACKING
    tracker.set_target(target)
    assert tracker.state == LOCKING and tracker._quad is None and tracker._flow_pts is None
    tracker.set_target(None)
    r = tracker.process(gray(scene.frame(SELECT + 9).image))
    assert r.state == NO_SURFACE and not r.visible and r.H is None


# --- compositing ---------------------------------------------------------------------------------

def test_premultiplied_compositing():
    dst = np.full((4, 4, 3), 100, np.uint8)
    src = np.zeros((4, 4, 3), np.float32)
    a = np.zeros((4, 4), np.float32)
    src[0, 0], a[0, 0] = 255, 255          # opaque white
    src[1, 1], a[1, 1] = 64, 128           # half-transparent, premultiplied (≈ white at 50 %)
    out = dst.copy()
    composite_premultiplied(out, src, a)
    assert (out[0, 0] == 255).all()
    assert (out[3, 3] == 100).all()        # transparent leaves the frame alone
    assert np.allclose(out[1, 1], 64 + 100 * (1 - 128 / 255), atol=1)
    faded = dst.copy()
    composite_premultiplied(faded, src, a, strength=0.0)
    assert (faded == dst).all()


def _disc_sprite(colour=(255, 255, 255)):
    rgba = np.zeros((1, 64, 64, 4), np.uint8)
    alpha = np.zeros((64, 64), np.uint8)
    cv2.circle(alpha, (32, 32), 24, 255, -1, cv2.LINE_AA)
    rgba[0, ..., :3] = colour          # straight alpha: full colour everywhere,
    rgba[0, ..., 3] = alpha            # coverage only in the alpha channel
    return Sprite.from_animation(Animation(rgba, [100], 0), shadow=0)


def test_soft_edges_do_not_leave_a_dark_fringe():
    sprite = _disc_sprite()
    assert (sprite.frames[..., :3].max(-1) <= sprite.frames[..., 3]).all()   # premultiplied
    frame = np.full((200, 200, 3), 255, np.uint8)
    quad = np.array([[40, 40], [160, 40], [160, 160], [40, 160]], np.float32)
    to_image = cv2.getPerspectiveTransform(np.float32([[0, 0], [64, 0], [64, 64], [0, 64]]), quad)
    render(frame, sprite.frames[0], to_image, quad)
    assert frame.min() >= 253      # white over white stays white, edges included


def test_effect_stays_inside_the_outline():
    sprite = Sprite.from_animation(Animation(np.full((1, 32, 32, 4), 255, np.uint8), [100], 0), shadow=0)
    frame = np.zeros((200, 200, 3), np.uint8)
    quad = np.array([[50, 40], [150, 60], [140, 150], [60, 140]], np.float32)
    big = cv2.getPerspectiveTransform(np.float32([[6, 6], [26, 6], [26, 26], [6, 26]]), quad)
    render(frame, sprite.frames[0], big, quad)   # sprite overflows the quad; clipping must hold
    mask = np.zeros((200, 200), np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    grown = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0     # the edge is feathered by about a pixel
    assert frame[~grown].max() == 0
    assert frame[mask > 0].mean() > 200


def test_placement_keeps_proportions_and_stays_put():
    A = placement((300, 225), (400, 500))
    corners = cv2.perspectiveTransform(np.float32([[[0, 0]], [[300, 0]], [[300, 225]]]), A).reshape(-1, 2)
    w, h = corners[1, 0] - corners[0, 0], corners[2, 1] - corners[1, 1]
    assert abs(w / h - 300 / 225) < 1e-6
    assert corners[0, 0] >= 0 and corners[1, 0] <= 400
    assert np.allclose(A, placement((300, 225), (400, 500)))
    assert np.allclose(placement((32, 32), (400, 500), fill=True) @ [32, 32, 1], [400, 500, 1])


def test_fader_takes_its_documented_time():
    f = Fader(fade_in=0.25, fade_out=0.2)
    assert f.update(True, 0.125) == pytest.approx(0.5)
    assert f.update(True, 1.0) == 1.0
    assert f.update(False, 0.1) == pytest.approx(0.5)
    assert f.update(False, 1.0) == 0.0


def test_animation_follows_its_own_clock():
    anim = alignment_grid(frames=10, duration_ms=50)
    sprite = Sprite.from_animation(anim, shadow=0)
    assert anim.index_at(0.0) == 0 and anim.index_at(0.049) == 0 and anim.index_at(0.051) == 1
    assert anim.index_at(0.5) == 0 and anim.index_at(0.74) == 4          # loops every 500 ms
    assert np.array_equal(sprite.frame_at(0.26), sprite.frames[5])


# --- recording -----------------------------------------------------------------------------------

def test_recordings_keep_real_time_with_an_uneven_frame_rate(tmp_path):
    rec = ClipRecorder(tmp_path / "clip", 30.0, (64, 48))
    path = rec.start()
    t, rng = 0.0, np.random.default_rng(0)
    for i in range(60):
        last = t
        rec.submit(np.full((48, 64, 3), i * 4 % 255, np.uint8), t)
        t += rng.choice([1 / 15, 1 / 30, 1 / 60])
    stats = rec.stop()
    assert stats.error is None and path.exists()
    assert abs(stats.written - (round(last * 30) + 1)) <= 1      # one output frame per 1/30 s of real time
    assert stats.repeated > 0 and stats.skipped > 0
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert abs(n - stats.written) <= 1


# --- worker: whole pipeline, source changes and clean-up ------------------------------------------

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "surface.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    scene = SurfaceScene(*SIZE)
    for f in scene.frames(0, 150):
        vw.write(f.image)
    vw.release()
    return path, scene


def _drain(worker, until, timeout=30.0):
    seen, frames = [], []
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            msg = worker.messages.get(timeout=0.05)
            seen.append(msg)
            if until(msg, frames):
                return seen, frames
        except queue.Empty:
            pass
        try:
            frames.append(worker.frames.get_nowait())
            if until(None, frames):
                return seen, frames
        except queue.Empty:
            pass
    raise AssertionError(f"timed out; messages: {[m[0] for m in seen]}")


def test_worker_tracks_records_and_releases_everything(clip, tmp_path):
    path, scene = clip
    opened = []

    def opener():
        src = VideoSource.open_file(path)
        opened.append(src)
        return src

    w = SurfaceWorker(opener, lambda: Sprite.from_animation(alignment_grid(), shadow=0), tmp_path)
    w.start()
    msgs, _ = _drain(w, lambda m, f: m is not None and m[0] == "opened")
    _, out_size, proc_size, sprite_name = msgs[-1][1:]
    assert sprite_name == "alignment grid"
    first = w.frames.get(timeout=5)
    quad = scene.frame(first.id).quad * proc_size[0] / SIZE[0]
    w.command("target", proc_gray(first.raw, proc_size), quad)
    w.command("record_start", True)
    _, frames = _drain(w, lambda m, f: any(x.result is not None and x.result.visible for x in f))
    tracked = next(x for x in frames if x.result is not None and x.result.visible)
    assert not np.array_equal(tracked.out, tracked.raw)     # the effect is drawn on the output...
    assert tracked.raw is not tracked.out                   # ...never on the frame used for tracking
    msgs, _ = _drain(w, lambda m, f: m is not None and m[0] == "stopped")
    kinds = [m[0] for m in msgs]
    assert "ended" in kinds and "recorded" in kinds
    recorded = next(m for m in msgs if m[0] == "recorded")[1]
    assert set(recorded) == {"composited", "original"}
    assert recorded["composited"].path.name.endswith("-with-effect.mp4") or \
        recorded["composited"].path.name.endswith("-with-effect.avi")
    assert recorded["original"].path.stem.endswith("-original")
    assert all(s.written > 0 and s.error is None for s in recorded.values())
    w.join(5)
    assert not w.is_alive()
    assert opened[0].cap is None                             # the source was released


def test_worker_reports_sources_that_cannot_open(tmp_path):
    w = SurfaceWorker(lambda: VideoSource.open_file(tmp_path / "missing.avi"), None, tmp_path)
    w.start()
    msgs, _ = _drain(w, lambda m, f: m is not None and m[0] == "stopped", timeout=10)
    assert msgs[0][0] == "error" and "not found" in msgs[0][1]


def test_bad_selection_is_reported_not_adopted(clip, tmp_path):
    path, _ = clip
    w = SurfaceWorker(lambda: VideoSource.open_file(path), None, tmp_path)
    w.command("pause")
    w.start()
    msgs, _ = _drain(w, lambda m, f: m is not None and m[0] == "opened")
    proc = msgs[-1][2]
    w.command("target", np.full(proc[::-1], 128, np.uint8),
              np.array([[10, 10], [200, 10], [200, 200], [10, 200]], np.float32))
    msgs, _ = _drain(w, lambda m, f: m is not None and m[0] == "target_error")
    assert w.target is None
    w.stop()
    _drain(w, lambda m, f: m is not None and m[0] == "stopped")
