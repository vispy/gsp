# ADR-0041: Paired synchronous frame outcomes

Status: accepted

Date: 2026-12-07

## Decision

Add optional in-process `scene.frame_outcomes.v1` alongside ADR-0040's frame
updates. `FrameOutcomeSession` extends `FrameUpdateSession` without changing the
legacy protocol's subscription signature. A producer may subscribe with
`on_prepare_frame(prepare, on_outcome=observe, scene_id=...)`, or use the paired
`display(frame_preparer=prepare, frame_outcome=observe)` hosted convenience.
The returned display object exposes its `frame_subscription`; the producer owns
that subscription, while the caller continues to own the session and window.
Closing the subscription releases both callbacks.

Each invocation of the preparer receives exactly one synchronous `FrameOutcome`
on that subscription: `COMMITTED` with a matching `FrameReceipt`, `CANCELLED`
when it returns `None`, or `FAILED` with the original exception. Request
preflight and pause failures do not invoke the preparer or observer. Outcomes
validate their status, request, receipt identity fields and exception pairing.
They are transient values; adapters do not retain traceback-bearing failures.

Notify before resuming presentation or retiring prior resources, while the
coordinator remains busy. Observers cannot reenter session mutation, rendering,
capture, refresh, unsubscribe or close. This lets a producer publish live source
state only when the corresponding canonical frame has actually been accepted.
Revision guesses cannot establish which producer transaction committed.

`COMMITTED` means canonical acceptance, not physical presentation. A later
resume or resource-retirement failure holds the renderer and raises, without a
second outcome. A failed observer also holds presentation. If preparation or
commit already failed, an ordinary observer exception is added as a note to the
original error; that original exception identity and cause are preserved. A
fatal observer `BaseException` instead propagates, chained from the first error.
Recovery from held state requires a fresh render or session closure.

Hosted adapters establish the subscription before installing input hooks or
processing an initial resize. Failed hosted initialization closes that token and
holds presentation. Producers must establish their initial source baseline before
calling display, because the first resize can arrive before display returns.

## Boundary and consequences

No wire schema changes, source-figure ownership rules, GUI toolkit dependency,
or Matplotlib-specific semantics enter core. Snapshot and live producers use the
same acceptance boundary. Adapters gate this capability on complete coordinated
frame support. Producers requiring confirmed outcomes reject legacy sessions
explicitly, rather than inferring success from a later revision number.
