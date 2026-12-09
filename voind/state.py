"""Tracking state machine.

Each frame is graded on its own (``Quality``); the state only changes after a
run of consistent grades, so one blurred frame does not flip the display and a
recovering scene has to prove itself before it is trusted again.

    INITIALIZING --confirm_after good--------------------> TRACKING
    TRACKING     --degrade_after non-good-----------------> DEGRADED
    DEGRADED     --restore_after good---------------------> TRACKING
    TRACKING / DEGRADED --lost_after failed---------------> LOST (reference dropped)
    LOST         --frame good enough to be a reference----> RECOVERING (new segment)
    RECOVERING   --confirm_after good---------------------> TRACKING
    RECOVERING   --acquire_fail_limit failed--------------> LOST (reference dropped)
    INITIALIZING --acquire_fail_limit failed--------------> INITIALIZING (reference dropped)

A *weak* frame interrupts a run of good frames without counting towards loss:
a scene that keeps producing weak frames stays DEGRADED instead of oscillating.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import TrackerParams


class State(str, Enum):
    INITIALIZING = "INITIALIZING"
    TRACKING = "TRACKING"
    DEGRADED = "DEGRADED"
    LOST = "LOST"
    RECOVERING = "RECOVERING"


class Quality(str, Enum):
    GOOD = "good"                  # enough inliers at a healthy ratio
    WEAK = "weak"                  # consistent, but thin support
    FAIL = "fail"                  # matching or geometry did not hold up
    NEW_REFERENCE = "new_reference"  # frame became the reference; nothing to compare yet
    NO_REFERENCE = "no_reference"    # no reference, and this frame cannot become one


@dataclass
class Step:
    previous: State
    state: State
    drop_reference: bool = False
    reason: str = ""

    @property
    def changed(self) -> bool:
        return self.previous is not self.state


class StateMachine:
    def __init__(self, params: TrackerParams):
        self.p = params
        self.reset()

    def reset(self) -> None:
        self.state = State.INITIALIZING
        self.good_streak = 0
        self.nongood_streak = 0
        self.fail_streak = 0

    @property
    def wants_reference(self) -> bool:
        return self.state in (State.INITIALIZING, State.LOST)

    def _clear_streaks(self) -> None:
        self.good_streak = self.nongood_streak = self.fail_streak = 0

    def update(self, quality: Quality) -> Step:
        p = self.p
        if quality is Quality.GOOD:
            self.good_streak += 1
            self.nongood_streak = self.fail_streak = 0
        elif quality is Quality.WEAK:
            self.good_streak = self.fail_streak = 0
            self.nongood_streak += 1
        elif quality is Quality.FAIL:
            self.good_streak = 0
            self.nongood_streak += 1
            self.fail_streak += 1
        elif quality is Quality.NEW_REFERENCE:
            self._clear_streaks()

        prev = self.state
        step = Step(prev, prev)

        if prev in (State.INITIALIZING, State.RECOVERING):
            if self.good_streak >= p.confirm_after:
                step.state = State.TRACKING
                step.reason = "recovered" if prev is State.RECOVERING else "confirmed"
            elif self.fail_streak >= p.acquire_fail_limit:
                step.state = State.LOST if prev is State.RECOVERING else State.INITIALIZING
                step.drop_reference = True
                step.reason = "acquisition_failed"
        elif prev is State.LOST:
            if quality is Quality.NEW_REFERENCE:
                step.state = State.RECOVERING
                step.reason = "new_reference"
        elif prev in (State.TRACKING, State.DEGRADED):
            if self.fail_streak >= p.lost_after:
                step.state = State.LOST
                step.drop_reference = True
                step.reason = "tracking_lost"
            elif prev is State.TRACKING and self.nongood_streak >= p.degrade_after:
                step.state = State.DEGRADED
                step.reason = "degraded"
            elif prev is State.DEGRADED and self.good_streak >= p.restore_after:
                step.state = State.TRACKING
                step.reason = "restored"

        if step.drop_reference:
            self._clear_streaks()
        self.state = step.state
        return step
