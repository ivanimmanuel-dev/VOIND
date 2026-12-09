# Manual test plan

Two parts. **Part one** checks the Surface experience on a real camera, **part two** exercises the Diagnostics page with real scenes. Each check says what to do and what you should see.

## Part one: the Surface experience

**Before you start.**

- Launch with `.\.venv\Scripts\python -m voind`. Prepare an animation first (`python -m voind prepare-gif …`), or use the alignment grid from **Settings → Surface → Effect**, which shows any slippage best.
- Print a picture with plenty of detail, A4 or larger, matte paper if you can. A poster or a book cover works too. Put it flat on a wall or a table in even light.
- Have a second patterned object nearby, ideally a different poster or book cover.
- Press **Open camera**, then turn on **Diagnostics** (`D`) whenever you want the numbers.

### S1. Select a textured printed image

**Do.** With the picture in view, press **Select surface**, click its four corners (try clicking them out of order), drag one handle a little, press **Undo**, put it back, and press **Use this surface**.

**Expect.**
- The picture freezes while you select; handles appear where you click, and the outline follows the corners you placed, not the order you clicked them.
- With all four down, the outline turns green and the bar reads *Looks trackable*. Selecting a plain patch of wall instead turns it orange with a reason, and **Use this surface** stays disabled.
- After confirming: *Locking on*, then *Tracking* within a few frames, and the effect sits inside the picture's edges, upright, with its proportions intact.

### S2. Move slowly sideways and tilt

**Do.** Walk the camera slowly left and right, then tilt it up and down and roll it a little, keeping the picture in view.

**Expect.** The effect stays glued to the picture and its perspective changes with the view. With the grid effect, the grid's corner marks stay on the picture's corners. On a still camera there is no visible shimmer.

**Note.** The speed or angle at which it first slips or drops, and how far off the corners look at the worst moment.

### S3. Move closer and farther

**Do.** Move in until the picture fills most of the frame, then back away until it is small.

**Expect.** The effect scales smoothly with the picture and never jumps. Very close, part of the picture leaves the frame and the effect keeps tracking. Very far, tracking eventually lets go, the effect fades out, and it returns as you come closer again.

**Note.** The distances at which tracking starts and stops.

### S4. Cover the target temporarily

**Do.** Cover the picture with your hand or a sheet of paper for about two seconds, then uncover it. Also try covering only a corner.

**Expect.**
- Full cover: within a fraction of a second the status reads *Surface lost* and the effect fades out, with no flashing. A moment later a card suggests pointing back at the surface.
- Uncovered: *Reacquiring* briefly, then *Tracking*, and the effect fades back in on the picture.
- Corner covered: tracking carries on from the visible part. The effect is drawn over your hand, which is expected (see *Occlusion* in the README).

### S5. Move it out of frame and bring it back

**Do.** Pan away until the picture is completely out of view, hold for a few seconds, and pan back.

**Expect.** The effect stays on the picture as it slides out of the frame, fades once the picture is gone, and comes back on the picture, not where it was last seen, once it is fully in view again.

### S6. Point at a different textured object

**Do.** With the picture out of view, point the camera at the second patterned object for ten seconds or more, from a few angles.

**Expect.** The status stays *Surface lost* (perhaps a brief *Reacquiring*), and the effect never appears on the other object. If it does, note what the object was and how long it took: that is the most important failure to report.

### S7. Record and replay a short demonstration

**Do.** Turn on **Settings → Surface → Also keep the original**, press **Record**, run through S2 to S5 in about twenty seconds, and stop. Open the `recordings` folder from **Settings → Surface → Show folder** and play both files.

**Expect.**
- Two files with the same timestamp: one ending in `-with-effect`, one in `-original`.
- The effect is in the first and not the second, and both play at the speed things happened, with the animation running at its normal pace.
- The video's length matches the time you were recording.

### Results

| # | Camera / resolution | Surface used | Lighting | Behaved as expected? | Observations |
|---|---|---|---|---|---|
| S1 | | | | | |
| S2 | | | | | |
| S3 | | | | | |
| S4 | | | | | |
| S5 | | | | | |
| S6 | | | | | |
| S7 | | | | | |

## Part two: the Diagnostics page

These six sessions exercise the Diagnostics page with real scenes. Record each one, then review it in Replay.

**Before you start.**

- Open the **Diagnostics** page, choose the camera index and press **Open camera**.
- Keep the Settings defaults (width 640, 1000 features, *Fundamental*) unless a step says otherwise.
- Press **Record** at the start of each scenario and stop it at the end, so each scenario is its own session.
- For each run, write down the session ID, the camera, the lighting and anything that surprised you.

### D1. Stationary camera, textured scene

**Setup.** Camera on a table or tripod, pointed at a bookshelf, a desk with objects, or a printed page with text. Even lighting. Do not touch the camera for 20 seconds.

**Look for.**
- Initializing turns into Tracking within a few frames.
- Hundreds of features and filtered matches; inlier ratio high and steady.
- Median displacement below 0.5 px and the Motion tile reads *Static*.
- The explanation stays *Tracking well* and mentions that there is no motion to measure yet.
- With a calibration loaded: no translation direction at any point.

**Note.** Whether sensor noise or lighting flicker ever pushes displacement above 0.5 px, and how often.

### D2. Slow camera movement

**Setup.** Same scene. Pan slowly left and right, then move the camera slowly forward and back, over about 30 seconds.

**Look for.**
- State stays Tracking; the Motion tile reads *Moving*.
- Median displacement follows the speed of movement and returns towards zero when you pause.
- Accepted matches (cyan) point consistently in the direction of image motion; rejected matches (violet) are few and scattered.
- With calibration: rotation during pans; during forward motion and with enough parallax, a translation direction labelled *mostly forward* or *mostly backward*.

**Note.** The pan speed at which the state first becomes Degraded. Whether the translation direction is stable or noisy from frame to frame.

### D3. Blank wall or covered lens

**Setup.** Start tracking a textured scene, then (a) point the camera at a plain wall for 5 seconds, return to the scene; (b) cover the lens with your hand for 5 seconds, uncover.

**Look for.**
- Feature count drops sharply; the state passes through Degraded to Lost within about a third of a second at 30 fps.
- A red outline and the *Tracking lost* label; displacement reads — and the Motion tile *No data*.
- The explanation names the cause: *Very dark and flat* for the covered lens, *Very little texture* for the wall.
- Wall: brightness mid-range, contrast low. Covered lens: brightness and contrast both low.
- After returning to the scene: Recovering with a new segment number, then Tracking.

**Note.** Whether a lightly textured wall still yields enough features to keep tracking, and what the inlier ratio looks like if it does.

### D4. Motion blur

**Setup.** Track a textured scene in normal room light (not bright daylight, so the exposure time is longer). Make quick, short sweeps of the camera, then hold it still.

**Look for.**
- Sharpness falls during sweeps and recovers when still.
- The informative pattern: feature counts may stay reasonable while filtered matches and inliers collapse, because blur changes the descriptors.
- Degraded during short sweeps; Lost during long ones, followed by recovery.
- Once tracking has settled long enough to learn what normal looks like, the explanation reads *Image is blurred* with the drop in sharpness against this session's normal.

**Note.** Compare sharpness values for blurred and still frames within this session. The absolute numbers depend on the scene, so the ratio between them is the useful part.

### D5. Recovery after tracking loss

**Setup.** Track a scene, cover the lens long enough to reach Lost (about 1 second), then uncover. Repeat three times, once returning to the same view and twice pointing somewhere new.

**Look for.**
- Each loss records a `tracking_lost` event and a `reference_reset` with reason `tracking_lost`.
- Each recovery records `reference_set` with reason `recovery`, a new segment number, then a `recovered` event after a run of good frames.
- Returning to the same view still produces a new segment. Continuity across a loss is never assumed.
- **Reset** (or `R`) produces the same reset/new-segment behaviour on demand.

### D6. Recording, replay and inspecting a failure

**Setup.** Record a 60-second session that includes at least one deliberate failure from D3 or D4. Stop recording, go to Replay and open the session from the library.

**Look for.**
- The session opens with status *complete* and no drop warnings (if drops are reported, note the counts and what else the machine was doing).
- The library row's state bar and the timeline band show the failure in orange and red where you expect it.
- The failure appears under *Problems* with a cause that matches what you did. Selecting it jumps to just before it; stepping frame by frame with ← → shows the measurements changing as the failure develops.
- The overlays in replay match what you saw live, and turning them off with `O` shows the plain footage.
- *Events* in the *This frame* card lists the state changes on the exact frames where they happened.
- **Export report** opens a report in your browser whose problem cards show the same causes, with before, worst and after frames.
- Close the window mid-recording once: the session should still be saved as *complete*, with the camera released.
- End the process abruptly mid-recording once (Task Manager → End task), relaunch and open that session: it should load with the incomplete notice and the frames committed up to that point.

### Results

| # | Session ID | Camera / resolution | Lighting | Expected behaviour seen? | Observations |
|---|---|---|---|---|---|
| D1 | | | | | |
| D2 | | | | | |
| D3a | | | | | |
| D3b | | | | | |
| D4 | | | | | |
| D5 | | | | | |
| D6 | | | | | |
