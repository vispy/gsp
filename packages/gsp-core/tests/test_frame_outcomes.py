"""Contract for paired frame preparation/outcome notifications (scene.frame_outcomes.v1).

The observer runs exactly once iff the preparer was invoked, while the
transaction is still busy (before hold/resume). Observer failures hold the
scene; a FAILED transaction keeps its original exception identity unless the
observer raised a BaseException cancellation.
"""

from dataclasses import FrozenInstanceError, replace
import inspect

import numpy as np
import pytest

import gsp
from gsp import (
    FrameOutcome,
    FrameOutcomeSession,
    FrameOutcomeStatus,
    FrameReceipt,
    FrameUpdateSession,
)
from gsp.frames import FRAME_OUTCOMES_CAPABILITY, FRAME_UPDATES_CAPABILITY
from gsp.protocol import CanvasSize

from test_frame_coordinator import harness


class Observer:
    """Record outcomes with the coordinator state seen from inside the callback."""

    def __init__(self, coordinator, calls, action=None):
        self.coordinator, self.calls, self.action = coordinator, calls, action
        self.outcomes = []
        self.states = []

    def __call__(self, outcome):
        self.calls.append(f"outcome:{outcome.status.value}")
        self.outcomes.append(outcome)
        self.states.append((self.coordinator.state, self.coordinator.can_draw))
        if self.action is not None:
            self.action(outcome)


def subscribed(prepare=None, action=None):
    c, state, calls, prepared = harness()
    observer = Observer(c, calls, action)
    token = c.subscribe(prepare or prepared, on_outcome=observer)
    return c, state, calls, prepared, observer, token


def request_for(prepared_requests):
    (request,) = prepared_requests
    return request


def recording(prepared, *, result="update", error=None):
    requests = []

    def prepare(request):
        requests.append(request)
        if error is not None:
            raise error
        return None if result is None else prepared(request)

    return prepare, requests


# ---------------------------------------------------------------------------
# Value type and public surface
# ---------------------------------------------------------------------------


def _request_and_receipt():
    c, state, calls, prepared = harness()
    captured = []

    def prepare(request):
        captured.append(request)
        return prepared(request)

    c.subscribe(prepare)
    receipt = c.refresh(expected_revision=0, source_generation=2)
    return captured[0], receipt


def test_outcome_value_validates_status_receipt_and_error():
    request, receipt = _request_and_receipt()
    error = RuntimeError("x")
    committed = FrameOutcome(request, FrameOutcomeStatus.COMMITTED, receipt)
    assert committed.receipt is receipt and committed.error is None
    assert FrameOutcome(request, FrameOutcomeStatus.CANCELLED).receipt is None
    assert FrameOutcome(request, FrameOutcomeStatus.FAILED, error=error).error is error
    assert FrameOutcome(request, FrameOutcomeStatus.FAILED, error=KeyboardInterrupt()).error
    with pytest.raises(FrozenInstanceError):
        committed.status = FrameOutcomeStatus.FAILED
    invalid = [
        (FrameOutcomeStatus.COMMITTED, None, None),
        (FrameOutcomeStatus.COMMITTED, receipt, error),
        (FrameOutcomeStatus.CANCELLED, receipt, None),
        (FrameOutcomeStatus.CANCELLED, None, error),
        (FrameOutcomeStatus.FAILED, None, None),
        (FrameOutcomeStatus.FAILED, receipt, error),
        (FrameOutcomeStatus.FAILED, None, "not an exception"),
    ]
    for status, r, e in invalid:
        with pytest.raises(ValueError):
            FrameOutcome(request, status, r, e)
    for field, value in (
        ("scene_id", "scene:other"),
        ("request_id", receipt.request_id + 1),
        ("source_generation", receipt.source_generation + 1),
        ("layout_snapshot_id", "layout:other"),
    ):
        with pytest.raises(ValueError, match="does not match"):
            FrameOutcome(request, FrameOutcomeStatus.COMMITTED, replace(receipt, **{field: value}))
    with pytest.raises(TypeError):
        FrameOutcome(object(), FrameOutcomeStatus.CANCELLED)
    with pytest.raises(TypeError):
        FrameOutcome(request, "committed", receipt)


def test_public_capability_and_protocol_leave_legacy_session_untouched():
    assert FRAME_OUTCOMES_CAPABILITY == "scene.frame_outcomes.v1"
    assert FRAME_UPDATES_CAPABILITY == "scene.frame_updates.v1"
    for name in ("FrameOutcome", "FrameOutcomeStatus", "FrameOutcomeHandler"):
        assert name in gsp.__all__ and hasattr(gsp, name)
    assert "FrameOutcomeSession" in gsp.__all__
    assert issubclass(FrameOutcomeSession, FrameUpdateSession)
    legacy = inspect.signature(FrameUpdateSession.on_prepare_frame).parameters
    assert "on_outcome" not in legacy
    paired = inspect.signature(FrameOutcomeSession.on_prepare_frame).parameters
    assert paired["on_outcome"].kind is inspect.Parameter.KEYWORD_ONLY
    assert paired["on_outcome"].default is None
    assert {s.value for s in FrameOutcomeStatus} == {"committed", "cancelled", "failed"}


def test_subscribe_rejects_non_callable_observer_without_registering():
    c, state, calls, prepared = harness()
    with pytest.raises(TypeError, match="outcome"):
        c.subscribe(prepared, on_outcome=42)
    assert not c.has_preparer
    c.subscribe(prepared)  # legacy subscription is still available
    assert c.refresh(expected_revision=0, source_generation=1).revision == 1
    assert calls == ["pause", "apply", "accept", "resume"]


# ---------------------------------------------------------------------------
# Exactly once, while busy, before resume/hold
# ---------------------------------------------------------------------------


def test_committed_outcome_precedes_resume_and_carries_the_returned_receipt():
    c, state, calls, prepared = harness()
    prepare, requests = recording(prepared)
    observer = Observer(c, calls)
    c.subscribe(prepare, on_outcome=observer)
    size = CanvasSize.reference_px(33, 21).with_requested_device_scale(1.25)
    receipt = c.refresh(expected_revision=0, source_generation=3, canvas_size=size)
    assert calls == ["pause", "apply", "accept", "outcome:committed", "resume"]
    (outcome,) = observer.outcomes
    assert outcome.request is request_for(requests)
    assert outcome.receipt == receipt and isinstance(receipt, FrameReceipt)
    assert outcome.error is None
    assert observer.states == [("committing", False)]
    assert c.can_draw and state["revision"] == 1
    # Exactly once per invoked preparer, also on the next transaction.
    c.refresh(expected_revision=1, source_generation=3)
    assert [o.status for o in observer.outcomes] == [FrameOutcomeStatus.COMMITTED] * 2
    assert observer.outcomes[1].request.request_id == outcome.request.request_id + 1


def test_cancelled_outcome_resumes_without_backend_mutation():
    c, state, calls, prepared = harness()
    prepare, requests = recording(prepared, result=None)
    observer = Observer(c, calls)
    c.subscribe(prepare, on_outcome=observer)
    original = state["scene"]
    assert c.refresh(expected_revision=0, source_generation=1) is None
    assert calls == ["pause", "outcome:cancelled", "resume"]
    (outcome,) = observer.outcomes
    assert outcome.request is request_for(requests)
    assert (outcome.receipt, outcome.error) == (None, None)
    assert observer.states == [("preparing", False)]
    assert c.can_draw and state["scene"] is original and state["revision"] == 0


@pytest.mark.parametrize("mode", ["preparer-error", "wrong-size", "wrong-topology"])
def test_failed_preparation_reports_the_identical_error_then_resumes(mode):
    c, state, calls, prepared = harness()
    failure = RuntimeError("source failure")

    def prepare(request):
        if mode == "preparer-error":
            raise failure
        update = prepared(request)
        if mode == "wrong-size":
            return replace(
                update, layers=(replace(update.layers[0], image=np.zeros((8, 8, 4), np.uint8)),)
            )
        return replace(update, views2d=(replace(update.views2d[0], id="view:other"),))

    observer = Observer(c, calls)
    c.subscribe(prepare, on_outcome=observer)
    with pytest.raises((RuntimeError, ValueError)) as info:
        c.refresh(expected_revision=0, source_generation=1)
    (outcome,) = observer.outcomes
    assert outcome.status is FrameOutcomeStatus.FAILED and outcome.receipt is None
    assert outcome.error is info.value
    if mode == "preparer-error":
        assert info.value is failure
    assert calls == ["pause", "outcome:failed", "resume"]
    assert observer.states == [("preparing", False)]
    assert c.can_draw and state["revision"] == 0


def test_backend_failure_reports_failed_before_hold_and_never_resumes():
    c, state, calls, prepared, observer, _ = subscribed()
    state["fail"] = True
    with pytest.raises(RuntimeError, match="partial") as info:
        c.refresh(expected_revision=0, source_generation=1)
    (outcome,) = observer.outcomes
    assert outcome.status is FrameOutcomeStatus.FAILED and outcome.error is info.value
    assert observer.states == [("committing", False)]
    assert calls == ["pause", "apply", "outcome:failed", "hold"]
    assert c.state == "held" and not c.can_draw and state["revision"] == 0


@pytest.mark.parametrize("mode", ["stale-revision", "stale-generation", "bad-views", "bad-size"])
def test_no_outcome_when_the_preparer_is_never_invoked(mode):
    c, state, calls, prepared = harness()
    prepare, requests = recording(prepared)
    observer = Observer(c, calls)
    c.subscribe(prepare, on_outcome=observer)
    c.refresh(expected_revision=0, source_generation=5)
    calls.clear()
    observer.outcomes.clear()
    view = state["scene"].views2d[0]
    kwargs = {
        "stale-revision": dict(expected_revision=0, source_generation=5),
        "stale-generation": dict(expected_revision=1, source_generation=4),
        "bad-views": dict(
            expected_revision=1, source_generation=5, views2d=(replace(view, id="view:x"),)
        ),
        "bad-size": dict(
            expected_revision=1,
            source_generation=5,
            canvas_size=CanvasSize.reference_px(20, 16, reference_dpi=144),
        ),
    }[mode]
    with pytest.raises((ValueError, TypeError)):
        c.refresh(**kwargs)
    assert observer.outcomes == [] and calls == [] and len(requests) == 1
    assert c.can_draw


def test_pause_failure_invokes_no_preparer_and_no_observer():
    c, state, calls, prepared = harness()
    prepare, requests = recording(prepared)
    observer = Observer(c, calls)
    c.subscribe(prepare, on_outcome=observer)

    def pause():
        raise RuntimeError("pause failed")

    c._pause = pause  # test-only fault injection on the coordinator harness
    with pytest.raises(RuntimeError, match="pause failed"):
        c.refresh(expected_revision=0, source_generation=1)
    assert requests == [] and observer.outcomes == []


# ---------------------------------------------------------------------------
# Observer failures and reentrancy
# ---------------------------------------------------------------------------


class ObserverError(Exception):
    pass


def _raise(error):
    def action(outcome):
        raise error

    return action


def test_observer_error_after_commit_holds_and_propagates():
    error = ObserverError("observer")
    c, state, calls, prepared, observer, token = subscribed(action=_raise(error))
    with pytest.raises(ObserverError) as info:
        c.refresh(expected_revision=0, source_generation=1)
    assert info.value is error
    assert calls == ["pause", "apply", "accept", "outcome:committed", "hold"]
    assert c.state == "held" and not c.can_draw
    # The backend accepted the frame; the producer must not reuse this scene.
    assert state["revision"] == 1
    with pytest.raises(RuntimeError, match="held"):
        c.refresh(expected_revision=1, source_generation=1)
    token.close()
    c.close()
    c.close()
    assert calls[-2:] == ["pause", "cleanup"]


def test_observer_error_on_cancel_holds_instead_of_resuming():
    error = ObserverError("observer")
    c, state, calls, prepared = harness()
    observer = Observer(c, calls, _raise(error))
    c.subscribe(lambda request: None, on_outcome=observer)
    with pytest.raises(ObserverError) as info:
        c.refresh(expected_revision=0, source_generation=1)
    assert info.value is error
    assert calls == ["pause", "outcome:cancelled", "hold"]
    assert c.state == "held" and state["revision"] == 0


@pytest.mark.parametrize("backend", [False, True])
def test_observer_exception_on_failure_keeps_original_identity_with_note(backend):
    failure = RuntimeError("source failure")
    observer_error = ObserverError("observer broke")

    def prepare(request):
        raise failure

    c, state, calls, prepared, observer, _ = subscribed(
        prepare=None if backend else prepare, action=_raise(observer_error)
    )
    state["fail"] = backend
    with pytest.raises(RuntimeError) as info:
        c.refresh(expected_revision=0, source_generation=1)
    raised = info.value
    if not backend:
        assert raised is failure
    assert observer.outcomes[0].error is raised
    assert any("observer" in note and "observer broke" in note for note in raised.__notes__)
    assert c.state == "held" and "resume" not in calls and calls.count("hold") >= 1


def test_observer_cancellation_wins_over_failure_and_chains_it():
    failure = RuntimeError("source failure")

    def prepare(request):
        raise failure

    c, state, calls, prepared, observer, _ = subscribed(
        prepare=prepare, action=_raise(KeyboardInterrupt())
    )
    with pytest.raises(KeyboardInterrupt) as info:
        c.refresh(expected_revision=0, source_generation=1)
    assert info.value.__cause__ is failure
    assert not getattr(failure, "__notes__", None)
    assert c.state == "held" and "resume" not in calls


def test_observer_cancellation_after_commit_propagates_and_holds():
    c, state, calls, prepared, observer, _ = subscribed(action=_raise(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        c.refresh(expected_revision=0, source_generation=1)
    assert c.state == "held" and calls[-1] == "hold" and "resume" not in calls


def test_preparer_cancellation_is_reported_as_failed_with_same_identity():
    interrupt = KeyboardInterrupt()

    def prepare(request):
        raise interrupt

    c, state, calls, prepared, observer, _ = subscribed(prepare=prepare)
    with pytest.raises(KeyboardInterrupt) as info:
        c.refresh(expected_revision=0, source_generation=1)
    assert info.value is interrupt
    (outcome,) = observer.outcomes
    assert outcome.status is FrameOutcomeStatus.FAILED and outcome.error is interrupt


def test_observer_cannot_reenter_unsubscribe_or_close():
    holder = {}
    seen = []

    def action(outcome):
        c = holder["c"]
        for attempt in (
            lambda: c.refresh(
                expected_revision=outcome.request.expected_revision + 1,
                source_generation=outcome.request.source_generation,
            ),
            holder["token"].close,
            c.close,
            lambda: c.subscribe(lambda r: None),
        ):
            with pytest.raises(RuntimeError):
                attempt()
            seen.append(True)

    c, state, calls, prepared, observer, token = subscribed(action=action)
    holder.update(c=c, token=token)
    receipt = c.refresh(expected_revision=0, source_generation=1)
    assert receipt is not None and len(seen) == 4
    assert calls == ["pause", "apply", "accept", "outcome:committed", "resume"]
    assert c.can_draw and c.has_preparer
    # After the transaction the same token detaches both callbacks.
    token.close()
    assert not c.has_preparer
    with pytest.raises(RuntimeError, match="preparer"):
        c.refresh(expected_revision=1, source_generation=1)
    assert len(observer.outcomes) == 1


def test_resubscription_replaces_observer_and_stale_token_is_inert():
    c, state, calls, prepared = harness()
    first, second = Observer(c, []), Observer(c, [])
    old = c.subscribe(prepared, on_outcome=first)
    old.close()
    c.subscribe(prepared, on_outcome=second)
    old.close()  # a closed token cannot detach the newer subscription
    c.refresh(expected_revision=0, source_generation=1)
    assert first.outcomes == [] and len(second.outcomes) == 1
    with pytest.raises(RuntimeError, match="already"):
        c.subscribe(prepared, on_outcome=first)


def test_legacy_subscription_after_paired_one_gets_no_outcomes():
    c, state, calls, prepared = harness()
    observer = Observer(c, calls)
    c.subscribe(prepared, on_outcome=observer).close()
    c.subscribe(prepared)
    c.refresh(expected_revision=0, source_generation=1)
    assert observer.outcomes == []
    assert calls == ["pause", "apply", "accept", "resume"]


def test_resume_failure_after_committed_outcome_holds():
    c, state, calls, prepared, observer, _ = subscribed()

    def resume():
        calls.append("resume")
        raise RuntimeError("drain failed")

    c._resume = resume  # test-only fault injection (e.g. a native layer drain)
    with pytest.raises(RuntimeError, match="drain"):
        c.refresh(expected_revision=0, source_generation=1)
    assert [o.status for o in observer.outcomes] == [FrameOutcomeStatus.COMMITTED]
    assert calls == ["pause", "apply", "accept", "outcome:committed", "resume", "hold"]
    assert c.state == "held"
