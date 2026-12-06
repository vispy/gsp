# Coordinated alpha preparation

The first GSP and VisPy2 alpha is planned to launch with final Datoviz v0.4. Intermediate engine candidates provide integration targets. The approved producer scope and six scientific examples are in the sibling VisPy2 `docs/first-release.md`.

## Candidate checks

Datoviz [0.4.0rc3 is published](https://github.com/datoviz/datoviz/releases/tag/v0.4.0rc3) and available from PyPI. The published Linux x86_64 wheel has SHA256 `ee760631a8e8f4382c710fd4be62aa4655d275d6b5d9621ce288e24df41eef95`. It differs from the December 4 candidate (`ad3edebca1961a2d5391fd69813ac1d24c78955600349c292433619e334da36c`); candidate results remain historical evidence. Published-artifact results are recorded separately in `conformance/qualification/2026-12-06-published-rc3.json`.

All product code must load from fresh wheels, with source bootstrap and native library overrides disabled. Native evidence uses Linux x86_64 with Mesa lavapipe under a virtual display. It does not establish physical GPU, macOS, Windows, HiDPI or manual interaction acceptance.

The gallery checks sixteen 800×600 captures, mixed-panel geometry, scalar data, retained point resources and pixels, bounded queries and mesh picking. The added live-input check injects raw native pointer events through real window routers, including initial drag, wheel, panel isolation, hosted resize and clean teardown. It explicitly does not record human interaction passes. The launch examples cover both adapters and Matplotlib SVG/PDF output.

Package builds use core metadata 2.4 for wheel and source distributions, preserving SPDX license fields while remaining readable by the qualification environment's Twine validator.

Exact results, source state and artifact hashes belong in `conformance/qualification/2026-12-04-rc3.json` and the appended qualification record. Historical October evidence remains unchanged.

The completed local candidate gate passed 902 GSP and 299 VisPy2 installed-wheel tests with no skips, sixteen gallery captures, both launch backends and all three installation combinations. Four wheels and four source distributions passed Twine; strict typing, lint, specification references and documentation builds also passed. The qualification record identifies the exact tested implementation commits; later evidence-only commits do not replace those identities.

The December 6 published-wheel gate passed 906 GSP and 316 VisPy2 installed-wheel tests without skips, sixteen gallery captures and the automated native input/update/query checks. Fresh source-distribution builds, three installation combinations, runtime resolution from PyPI, metadata/license checks and strict documentation builds also passed. All 83 Python/typing payload files matched the built wheels. See the `conformance/qualification/2026-12-06-published-rc3.json` for exact identities and exclusions.

## Remaining release gates

1. Review the [Datoviz RC4 requests](datoviz-rc4-requests.md), including panel titles, and finish the engine's existing mandatory final profile. Keep deferred capabilities honest.
2. Run the paired GUI review on the release candidate. Accept 2D pan/zoom, resize and closing; resolve or explicitly retain experimental 3D mouse navigation. Automated raw-input checks do not replace this review.
3. Repeat exact-wheel and installed-consumer checks on supported release platforms, recording unavailable physical hardware separately.
4. The workspace lock now resolves published RC3 from PyPI; `uv lock --check` passes. Ordinary index resolution of the runtime is checked with local downstream wheels. GSP and VisPy2 remain unpublished, so fully index-only downstream installation still awaits their coordinated publication. Repeat resolution and qualification for final artifacts.
5. Freeze final versions, rebuild distributions, run package metadata/license checks and requalify those exact artifacts. The candidate version remains `0.2.0a1`; no stable API claim or publication has been made.
6. Publish the dependency packages first in one coordinated launch, followed by VisPy2. Publication requires maintainer approval of the final content and action.
