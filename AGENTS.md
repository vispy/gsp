# AGENTS.md

## Authority

Follow this order: project charter, architecture, specification, accepted ADRs, conformance, then
implementation. Source material from `GSP_API` is not authoritative merely because it exists.

## Repository boundary

- `gsp-core` must not depend on Matplotlib, Datoviz, VisPy2, legacy GSP objects, network, or Pydantic.
- Adapters depend on `gsp-core`; core never imports adapters.
- Backend discovery is lazy and metadata inspection creates no graphics resources.
- Unsupported behavior and adaptations are explicit and diagnostic-bearing.
- Do not add remotes, push, tag, publish, or import legacy Git history without owner approval.

## Migration

Record source commit/path/blob provenance for every imported file. Do not copy an archive-only
component wholesale. Validate built wheels rather than relying only on editable source imports.

## Before committing

Before every commit, stage the intended changes and run `just pre-commit-check`. Do not commit if it fails. If `just format` changes files, inspect and re-stage them before rerunning the check.

## Release-review handoff

Before handing release-review material to the maintainer, perform an AI visual/layout inspection
of the actual candidate images and representative motion frames on both backends, plus the
review page at desktop and narrow widths. Check clipping, plot and guide spacing, colorbar
reserves, overlaps, legibility and rendering seams. Record artifact identities and findings;
capture/hash checks alone do not establish visual readiness. Keep unresolved defects explicit
and AI findings separate from maintainer judgments. Repeat affected checks after changes.
