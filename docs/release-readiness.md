# Coordinated alpha preparation

The first GSP and VisPy2 alpha is planned to launch with final Datoviz v0.4. Intermediate engine candidates provide integration targets. The approved producer scope and six scientific examples are in the sibling VisPy2 `docs/first-release.md`.

## Candidate checks

Local checks use the Linux x86_64 RC3 wheel from the hosted source archive at `c6e9671a2362a47a85cdede9860e84ffb29252d1`, SHA256 `ad3edebca1961a2d5391fd69813ac1d24c78955600349c292433619e334da36c`. This is a candidate artifact, not a frozen or published release. The later Datoviz `bed30a9ac` change repairs audit fingerprints and does not change this wheel's identity.

All product code must load from fresh wheels, with source bootstrap and native library overrides disabled. Native evidence uses Linux x86_64 with Mesa lavapipe under a virtual display. It does not establish physical GPU, macOS, Windows, HiDPI or manual interaction acceptance.

The gallery checks sixteen 800×600 captures, mixed-panel geometry, scalar data, retained point resources and pixels, bounded queries and mesh picking. The added live-input check injects raw native pointer events through real window routers, including initial drag, wheel, panel isolation, hosted resize and clean teardown. It explicitly does not record human interaction passes. The launch examples cover both adapters and Matplotlib SVG/PDF output.

Package builds use core metadata 2.4 for wheel and source distributions, preserving SPDX license fields while remaining readable by the qualification environment's Twine validator.

Exact results, source state and artifact hashes belong in `conformance/qualification/2026-12-04-rc3.json` and the appended qualification record. Historical October evidence remains unchanged.

The completed local candidate gate passed 902 GSP and 299 VisPy2 installed-wheel tests with no skips, sixteen gallery captures, both launch backends and all three installation combinations. Four wheels and four source distributions passed Twine; strict typing, lint, specification references and documentation builds also passed. The qualification record identifies the exact tested implementation commits; later evidence-only commits do not replace those identities.

## Remaining release gates

1. Review the [Datoviz RC4 requests](datoviz-rc4-requests.md), including panel titles, and finish the engine's existing mandatory final profile. Keep deferred capabilities honest.
2. Run the paired GUI review on the release candidate. Accept 2D pan/zoom, resize and closing; resolve or explicitly retain experimental 3D mouse navigation. Automated raw-input checks do not replace this review.
3. Repeat exact-wheel and installed-consumer checks on supported release platforms, recording unavailable physical hardware separately.
4. Once RC3-or-later is published, refresh the workspace lock with `uv lock` and check ordinary index resolution. Currently the package index only supplies Datoviz through RC2, so the existing lock is historical and cannot resolve the new adapter dependency yet. Candidate development installs explicit wheels; do not lower the runtime requirement to satisfy the old index.
5. Freeze final versions, rebuild distributions, run package metadata/license checks and requalify those exact artifacts. The candidate version remains `0.2.0a1`; no stable API claim or publication has been made.
6. Publish the dependency packages first in one coordinated launch, followed by VisPy2. Publication requires maintainer approval of the final content and action.
