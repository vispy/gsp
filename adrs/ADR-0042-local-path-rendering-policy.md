# ADR-0042: Local per-path rendering preferences

Status: accepted

Date: 2026-12-08

## Decision

Local session requests may carry immutable `PathRenderingOptions`. This is a
local rendering preference, not a wire-protocol extension or a change to the
semantic PathVisual data. STROKED remains the default. AUTO and ENVELOPE opt into
backend representations only for individually dense, eligible paths. Sparse or
ineligible paths retain STROKED. Unsupported explicit session policies fail before
native resources are created; they are not silently ignored.

The optional `PathRenderingSession` inspection protocol reports policy,
requested/effective mode and reason per visual. Unknown effective state stays
unknown until the current values are emitted. Native fallback remains visible.
Selection thresholds are advisory heuristics measured against publication-time
panel width in framebuffer pixels, not calibrated timing predictions.

Eligibility is cached during publication and authored updates. Navigation and
report inspection never rescan source arrays. Retained updates preflight before
mutation, reset non-default paths before uploading incompatible values, and
reapply the per-visual decision. Existing fail-closed native mutation rules apply.

ENVELOPE carries no segment identity. Queries on it return UNSUPPORTED rather
than fabricating item identity. This limit and differences in stroke appearance
must remain documented. No query parity or universal speedup is implied.

## Boundary

Adapters own capability checks, native calls and diagnostics. Producers consume
only the public session/report interfaces. UI warnings belong in the producer,
not the protocol. Public AUTO calibration remains native-owned; no adapter may
bypass it or pretend that a requested mode is the effective mode.

See [the policy contract](../docs/path-rendering.md) and adapter regression tests.
