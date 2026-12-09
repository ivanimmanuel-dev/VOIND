from voind.config import TrackerParams
from voind.state import Quality as Q
from voind.state import State, StateMachine

P = TrackerParams()


def run(sm, qualities):
    return [sm.update(q) for q in qualities]


def tracking_machine():
    sm = StateMachine(P)
    run(sm, [Q.NEW_REFERENCE] + [Q.GOOD] * P.confirm_after)
    assert sm.state is State.TRACKING
    return sm


def test_initializing_confirms_after_consecutive_good_frames():
    sm = StateMachine(P)
    steps = run(sm, [Q.NEW_REFERENCE] + [Q.GOOD] * (P.confirm_after - 1))
    assert sm.state is State.INITIALIZING
    step = sm.update(Q.GOOD)
    assert step.changed and step.state is State.TRACKING and step.reason == "confirmed"
    assert not any(s.drop_reference for s in steps)


def test_single_failures_do_not_change_state():
    sm = tracking_machine()
    pattern = [Q.GOOD, Q.FAIL, Q.FAIL] * 30  # never degrade_after (3) non-good in a row
    assert not any(s.changed for s in run(sm, pattern))
    assert sm.state is State.TRACKING


def test_degrade_and_restore_use_hysteresis():
    sm = tracking_machine()
    run(sm, [Q.WEAK] * P.degrade_after)
    assert sm.state is State.DEGRADED
    run(sm, [Q.GOOD] * (P.restore_after - 1))
    assert sm.state is State.DEGRADED
    assert sm.update(Q.GOOD).state is State.TRACKING


def test_weak_frames_hold_degraded_without_losing_tracking():
    sm = tracking_machine()
    run(sm, [Q.WEAK] * 200)
    assert sm.state is State.DEGRADED


def test_loss_after_consecutive_failures_drops_the_reference():
    sm = tracking_machine()
    steps = run(sm, [Q.FAIL] * P.lost_after)
    assert [s.state for s in steps if s.changed] == [State.DEGRADED, State.LOST]
    assert steps[-1].drop_reference and steps[-1].reason == "tracking_lost"
    assert sum(s.drop_reference for s in steps) == 1


def test_lost_stays_lost_until_a_reference_is_available():
    sm = tracking_machine()
    run(sm, [Q.FAIL] * P.lost_after)
    assert not any(s.changed for s in run(sm, [Q.NO_REFERENCE] * 50))
    step = sm.update(Q.NEW_REFERENCE)
    assert step.state is State.RECOVERING


def test_recovery_needs_confirmation():
    sm = tracking_machine()
    run(sm, [Q.FAIL] * P.lost_after + [Q.NEW_REFERENCE])
    steps = run(sm, [Q.GOOD] * P.confirm_after)
    assert steps[-1].state is State.TRACKING and steps[-1].reason == "recovered"
    assert all(s.state is State.RECOVERING for s in steps[:-1])


def test_failed_recovery_returns_to_lost_and_drops_reference():
    sm = tracking_machine()
    run(sm, [Q.FAIL] * P.lost_after + [Q.NEW_REFERENCE, Q.GOOD])
    steps = run(sm, [Q.FAIL] * P.acquire_fail_limit)
    assert steps[-1].state is State.LOST and steps[-1].drop_reference


def test_failed_initialization_retries_from_initializing():
    sm = StateMachine(P)
    steps = run(sm, [Q.NEW_REFERENCE] + [Q.FAIL] * P.acquire_fail_limit)
    assert steps[-1].drop_reference and sm.state is State.INITIALIZING
