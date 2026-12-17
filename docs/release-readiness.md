# Coordinated alpha preparation

GSP 1.0.0a1 and VisPy2 2.0.0a1 target Datoviz 0.4.0rc4. Qualify the exact RC4 wheels before releasing the alpha. Final Datoviz 0.4 and stable downstream releases require separate acceptance. The approved producer scope and six scientific examples are in the sibling VisPy2 `docs/first-release.md`.

## Matching the Datoviz runtime

Use the paired Datoviz candidate wheel for RC4 development. The adapter still accepts RC3
for the earlier API subset. RC3 lacks the analytic stock symbols, framed distance fields
and configurable marker hit radius used by the current marker pipeline. A marker item
query without the radius API reports an unsupported operation. Check both hollow centers
and misses after zooming, and verify that filtering or replacing rows preserves source IDs.

Before publishing the coordinated alpha, set the runtime requirement to the release
that provides these APIs and repeat the isolated installation checks.

## December 7 review baseline

The reviewed downstream changes are integrated into both repositories' `main` branches.
The December 7 code baseline is GSP `d7958cc` paired with VisPy2 `d9ecf1d`; the latter includes
a test-only process-liveness race fix and builds the same producer wheel as reviewed `8fda895`.
GSP [CI](https://github.com/vispy/gsp/actions/runs/47809598915), VisPy2
[CI](https://github.com/vispy/vispy2/actions/runs/47810210617), and the published-RC3
[compatibility gate](https://github.com/vispy/vispy2/actions/runs/47810210641) passed on these
revisions. VisPy2's `.github/gsp-revision` pins the paired GSP commit.

The installed review candidate passed 1,040 GSP and 335 VisPy2 tests. Sixteen opt-in native
GSP cases and five native media cases were covered separately by passing 22-test and 19-test
gates. The test-only follow-up passed 337 VisPy2 tests. These counts describe distinct runs;
they are not a claim that the generic suites ran without skips. The AI inspected current
stills, representative motion frames and desktop/narrow dashboard layouts. The maintainer
accepted the updated mesh/sphere/vector example with approximate Matplotlib depth.

The local review used a development Datoviz wheel from `9a4178116`, native library SHA256
`8c66fa3694431466f2c5f11de9a2f15b87fe8afbe7c40429b87e78782f381431`.
This is neither the published RC3 wheel nor the finished RC4 artifact. Native RC4 work has
advanced independently; downstream qualification must run again against its selected build.
The portable record is
[`2026-12-07-main-integration.json`](https://github.com/vispy/gsp/blob/main/conformance/qualification/2026-12-07-main-integration.json).

## Historical RC3 candidate checks

Datoviz [0.4.0rc3 is published](https://github.com/datoviz/datoviz/releases/tag/v0.4.0rc3) and available from PyPI. The published Linux x86_64 wheel has SHA256 `ee760631a8e8f4382c710fd4be62aa4655d275d6b5d9621ce288e24df41eef95`. It differs from the December 4 candidate (`ad3edebca1961a2d5391fd69813ac1d24c78955600349c292433619e334da36c`); candidate results remain historical evidence. Published-artifact results are recorded separately in `conformance/qualification/2026-12-06-published-rc3.json`.

All product code must load from fresh wheels, with source bootstrap and native library overrides disabled. Native evidence uses Linux x86_64 with Mesa lavapipe under a virtual display. It does not establish physical GPU, macOS, Windows, HiDPI or manual interaction acceptance.

The gallery checks sixteen 800×600 captures, mixed-panel geometry, scalar data, retained point resources and pixels, bounded queries and mesh picking. The added live-input check injects raw native pointer events through real window routers, including initial drag, wheel, panel isolation, hosted resize and clean teardown. It explicitly does not record human interaction passes. The launch examples cover both adapters and Matplotlib SVG/PDF output.

Package builds use core metadata 2.4 for wheel and source distributions, preserving SPDX license fields while remaining readable by the qualification environment's Twine validator.

Exact results, source state and artifact hashes belong in `conformance/qualification/2026-12-04-rc3.json` and the appended qualification record. Historical October evidence remains unchanged.

The completed local candidate gate passed 902 GSP and 299 VisPy2 installed-wheel tests with no skips, sixteen gallery captures, both launch backends and all three installation combinations. Four wheels and four source distributions passed Twine; strict typing, lint, specification references and documentation builds also passed. The qualification record identifies the exact tested implementation commits; later evidence-only commits do not replace those identities.

The December 6 published-wheel gate passed 906 GSP and 316 VisPy2 installed-wheel tests without skips, sixteen gallery captures and the automated native input/update/query checks. Fresh source-distribution builds, three installation combinations, runtime resolution from PyPI, metadata/license checks and strict documentation builds also passed. All 83 Python/typing payload files matched the built wheels. See the `conformance/qualification/2026-12-06-published-rc3.json` for exact identities and exclusions.

## Remaining release gates

1. Obtain the selected RC4 revision, exact wheel and engine acceptance record from the
   independent Datoviz lane. The [RC4 requests](datoviz-rc4-requests.md) describe downstream
   requirements; earlier development-wheel checks cannot qualify a newer engine.
2. Freeze the intended versions and dependency range, synchronize GSP sibling pins and VisPy2
   extras, and rebuild wheels and source archives from clean recorded revisions. The current
   preview targets GSP `1.0.0a1` and VisPy2 `2.0.0a1`.
3. Qualify those exact artifacts in fresh producer-only, Matplotlib and combined environments.
   Include metadata/license checks, source-archive rebuilds, installed import provenance,
   native input/update/query cases, export formats and supported-platform checks. Record
   unavailable physical hardware separately.
4. Regenerate affected review media, perform AI visual/layout inspection and obtain maintainer
   acceptance of changes introduced by the selected engine or rebuilt artifacts. Keep prior
   approvals attached to their original candidates. Review 2D/3D navigation, resize, closing
   and HiDPI on the available physical platforms; automated input is separate evidence.
5. After approval, publish the selected Datoviz runtime before consumers that require it,
   then `gsp-core`, the two GSP adapters, and VisPy2. Uploads and tags require explicit
   maintainer authorization. Check fully index-only installation of producer-only and both
   adapter combinations after publication; before publication, local-wheel resolution is
   the available evidence. Do not overwrite an already uploaded distribution/version.
