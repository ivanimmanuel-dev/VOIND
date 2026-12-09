"""Builds the real interface and walks every page, without opening any source."""

import tkinter as tk

import pytest

from voind import cli
from voind.demo import write_demo_video


@pytest.fixture
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    r.withdraw()
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass  # the app already closed its window


def test_pages_build_and_replay_a_session(root, tmp_path):
    from voind.ui.app import App

    clip = write_demo_video(tmp_path / "demo.avi")
    db = tmp_path / "s.db"
    assert cli.main(["process", str(clip), "--db", str(db)]) == 0

    app = App(root, db_path=db, headless=True)
    assert app.page == "surface"
    assert app.live.worker is None and app.surface.worker is None  # nothing opens until asked
    for page in ("settings", "replay", "live", "surface", "replay"):
        app.show(page)
        root.update()

    from voind.storage import SessionStore
    store = SessionStore(db)
    sid = store.list_sessions()[0]["id"]
    store.close()
    app.replay.load(db, sid)
    root.update()
    assert [i.worst for i in app.replay.incidents] == ["LOST", "LOST"]
    app.replay.open_incident(1)
    assert app.replay.status.state.cget("text") == "Tracking"  # opens a little before the failure
    app.set_flag("enabled", False)
    app.replay.seek(app.replay.incidents[1].onset + 5, keep_highlight=True)
    root.update()
    assert app.replay.status.state.cget("text") == "Lost"
    assert app.replay.status.headline.cget("text") == "Tracking lost"
    app.replay.show_library()
    root.update()


def _pump(root, until, timeout=30.0):
    import time
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        root.update()
        if until():
            return
        time.sleep(0.01)
    import inspect
    raise AssertionError(f"timed out waiting for: {inspect.getsource(until).strip()}")


def test_surface_page_select_and_track(root, tmp_path):
    from voind.capture import VideoSource
    from voind.scene import SurfaceScene
    from voind.surface import image_to_display
    from voind.ui.app import App

    root.deiconify()
    root.geometry("1400x900")
    scene = SurfaceScene(640, 360)
    clip = tmp_path / "surface.avi"
    import cv2
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for f in scene.frames(0, 120):
        vw.write(f.image)
    vw.release()

    app = App(root, db_path=tmp_path / "s.db", headless=True)
    app.recordings_dir = tmp_path / "recordings"
    page = app.surface
    page._start(lambda: VideoSource.open_file(clip), "file", "Opening…")
    _pump(root, lambda: page.last is not None)
    page.begin_select()
    assert page.mode == "select" and not page.btn_confirm.enabled
    quad = scene.frame(page.last.id).quad
    for i in (0, 2, 1, 3):                                     # any click order works
        x, y = image_to_display(*quad[i], page.stage.image_size, page.stage.view_size())
        page._press(type("Click", (), {"x": x, "y": y})())
        page._release(None)
    assert page.sel_quad is not None and page.sel_problem == "" and page.btn_confirm.enabled
    page.undo_corner()
    assert not page.btn_confirm.enabled
    x, y = image_to_display(*quad[3], page.stage.image_size, page.stage.view_size())
    page._press(type("Click", (), {"x": x, "y": y})())
    page._release(None)
    page.confirm_select()
    assert page.mode == "live" and page.has_target
    _pump(root, lambda: page.last is not None and page.last.result is not None and page.last.result.visible)
    page.toggle_diag()
    root.update()
    worker = page.worker
    app.close()
    _pump(root, lambda: not worker.is_alive(), timeout=15)   # closing releases the video


def test_images_freed_on_a_worker_thread_wait_for_the_tk_thread(root):
    import gc
    import threading
    from PIL import Image
    from voind.ui import theme as T

    class Holder:                       # a reference cycle, like a widget and its parent
        pass
    gc.collect()
    h = Holder()
    h.me, h.photo = h, T.Photo(Image.new("RGB", (4, 4)))
    name = str(h.photo)
    del h
    gc.disable()                        # make sure the worker thread is the one that collects
    try:
        t = threading.Thread(target=gc.collect)
        t.start()
        t.join(timeout=10)
    finally:
        gc.enable()
    assert not t.is_alive()
    assert name in root.tk.call("image", "names")      # parked, not deleted off-thread
    T.reap_photos()
    assert name not in root.tk.call("image", "names")
