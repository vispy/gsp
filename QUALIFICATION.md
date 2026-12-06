# Local bootstrap qualification

## 2026-12-06 published RC3 wheel

Fresh local GSP and VisPy2 distributions passed against the published PyPI Datoviz `0.4.0rc3` Linux x86_64 wheel, SHA256 `ee760631a8e8f4382c710fd4be62aa4655d275d6b5d9621ce288e24df41eef95`. This artifact differs from the December 4 candidate; earlier records remain unchanged.

Installed-wheel suites passed **906 GSP and 316 VisPy2 tests, without skips**, including the six launch examples on both backends and Matplotlib vector output. The gallery validated sixteen 800×600 captures plus retained updates, bounded queries, mesh picking, scientific grids and automated native drag/wheel, mixed-panel routing, resize and teardown. All 83 Python/typing payload files matched their current source files byte-for-byte; product imports and the native library came from the wheel environment.

Four source archives rebuilt successfully, all eight distributions passed Twine, and fresh producer-only, Matplotlib and combined installations passed. A separate install check resolved the runtime from PyPI with only local downstream wheels supplied. The GSP workspace lock now includes RC3 and passes `uv lock --check`; both strict documentation builds passed.

The [published RC3 record](conformance/qualification/2026-12-06-published-rc3.json) binds exact source commits, artifact hashes, installed import paths and logs. Logs, wheels, capture manifests and scripts remain in the sibling `qualification/2026-12-06-published-rc3/` directory. Initial harness copies omitted documentation; corrected copies passed without product changes.

This gate used Linux Mesa lavapipe under Xvfb. Physical-platform and human GUI acceptance, experimental 3D navigation review, engine final-profile work and final-artifact qualification remain open. GSP and VisPy2 remain unpublished; fully index-only downstream installation is still pending. No commit, push, tag or publication occurred.

## 2026-12-04 unattended review preparation

GSP `5f4ad47d132f84177b7c4b070aec2767eaf109aa` adds a regression fix for callbacks queued before teardown: closed 2D and 3D navigation handlers return before touching native resources. The four added tests also cover rejected same-size structural updates and partial native upload failure without publishing a revision.

The refreshed installed-wheel suite passed 906 tests without skips. The exact-wheel gallery passed sixteen captures and its native input/update/query checks against the unchanged RC3 runtime. Source-distribution builds and producer-only, Matplotlib and combined installations passed for all four project distributions. The [review qualification record](conformance/qualification/2026-12-04-review.json) binds the package, media and browser evidence to hashes and source identities.

The local dashboard contains twenty visual cases and three reading decisions, with 41 PNGs and ten four-second scripted videos. Browser checks cover native backend launch, video playback, before/after zoom, persistent notes, edits during save and mobile layout. Focused regression tests cover stale-tab rejection and shutdown guards. Automated tests use isolated feedback directories and create no maintainer acceptance. See VisPy2 `docs/review-dashboard.md` for startup and repeatable browser checks.

Physical interaction, platform acceptance, compatible runtime publication and the coordinated final release remain separate gates. Datoviz was unchanged and nothing was pushed or published.

## 2026-12-04 exact RC3 candidate wheels

Qualified GSP source: `5d8346c0d4905b1337f2a57ca9eb616d6bad4499`. Qualified VisPy2 source: `e11080c6ea357f531dffbc4ade3357abbbd70412`. Both checkouts were clean during the exact-wheel gallery gate. All 83 Python/typing payload files in the four wheels were compared byte-for-byte with those source trees. The [qualification record](conformance/qualification/2026-12-04-rc3.json) contains project and runtime wheel hashes, imported module/native-library identity, script hashes and capture evidence.

Datoviz came from the existing Linux x86_64 RC3 candidate wheel built from source archive `c6e9671a2362a47a85cdede9860e84ffb29252d1`, SHA256 `ad3edebca1961a2d5391fd69813ac1d24c78955600349c292433619e334da36c`. Source bootstrap and native library overrides were disabled. No Datoviz checkout files were changed.

| Check | Result |
| --- | --- |
| GSP tests against installed wheels, copied outside source trees | 902 passed, none skipped |
| VisPy2 tests against installed wheels, both launch backends | 299 passed, none skipped |
| Exact-wheel gallery | 16 captures at 800×600 |
| Raw native input | Initial drag, wheel, horizontal/vertical mixed-panel isolation and hosted resize passed |
| Native lifecycle | A real bounded frame followed by app stop during the session loop; unsubscribe before destruction passed |
| Caller-supplied fixed layout | Resize invalidates navigation and produces stale queries until rerender |
| Installation combinations | Producer-only, Matplotlib, and both-adapter dependency resolution passed with candidate wheels |
| Packaging | Four wheels and four source distributions passed Twine; SPDX license and metadata 2.4 verified |
| Source checks | Strict mypy (70 GSP and 11 VisPy2 files), Ruff, specification traceability and strict documentation builds passed |

The runtime used Mesa lavapipe under Xvfb on Linux x86_64. This is candidate qualification, not physical GPU, macOS, Windows, HiDPI, real OS window-close or human interaction acceptance. Live 3D remains experimental. Ordinary package-index installation and workspace lock refresh await a compatible published runtime; final versions and final artifacts need their own gate. Hosted workflow changes were checked locally, not dispatched. See [release readiness](docs/release-readiness.md).

Full logs, wheels, captures and installation environments remain outside the repositories under the sibling `qualification/2026-12-04-rc3/` directory. No push, tag or publication occurred.

## 2026-10-05 early refactor and frozen pre-RC3 gate

GSP baseline: `2b4c7f78a4cfae9b793f13a6704a505152557621`.
VisPy2 baseline: `fcafe1b82944b6a25716a65ec664b7ae0816a035`.
Both candidate working trees contain the uncommitted audit changes. The manifest records their
baseline commits, tracked diffs, and changed/untracked file hashes; it does not claim that the
tested wheels equal either baseline commit.

Datoviz remained clean at frozen main `066a7451195b38c5e95dcf7af7383b89ec5ec903`. Its Python
bindings came from that checkout and its existing Linux native library came from
`build/src/libdatoviz.so`, SHA-256
`2b11f53ba0c891be99a3223747ec1837319580e5112ae11964e6d48c3e8549b1`.
This is source-binding/native-build qualification of the pre-RC3 baseline; the native library was
not rebuilt in this gate, and this is not qualification of a future published RC3 wheel or a
released RC2 runtime. Datoviz code was not changed.

| Gate | Result |
|---|---|
| Complete GSP source tests, including traceability | 898 passed |
| Complete VisPy2 source tests | 229 passed |
| Fresh installed wheels, tests outside both repositories | 898 GSP + 229 VisPy2 passed |
| GSP wheel suite without source runtime bootstrap | 887 passed, 11 native-source tests skipped |
| Strict mypy | 70 GSP + 11 VisPy2 source files clean |
| Pinned Ruff, diff checks, justfile parsing | passed |
| Specification destinations/IDs/evidence paths | passed; domain evidence is not per-rule coverage |
| Strict GSP and VisPy2 documentation builds | passed |
| Isolated-wheel gallery | 16 pixel-exact 800×600 captures validated |
| Retained point updates, both backends | stable native identity, changed pixels, fresh HIT/MISS, atomic structural rejection |
| Public Datoviz single-mesh FACE extension | triangle HIT, native-freshness MISS, stale pick-scene rejection |
| New scientific grid, both backends | 2×2 panels, histogram, filled band, points, linked ranges, reference spans; colored content in each resolved panel |

The installed-wheel tests explicitly proved all four project imports under the wheel environment's
`site-packages`. The gallery additionally unpacks the four wheels into its own isolated project
site, copies check scripts outside both repositories, and records the probed Datoviz binding and
native-library hash. The GSP wheel suite used explicit source bootstrap for the eleven native
tests; all GSP/adapter product code still came from wheels.

| Candidate wheel | SHA-256 |
|---|---|
| `gsp_core-0.2.0a1-py3-none-any.whl` | `b028dbe48be42f9c47e0a8bf2ff5c58f0be67287eef25c718e1dd0ca987fb7c9` |
| `gsp_matplotlib-0.2.0a1-py3-none-any.whl` | `40c8cac9ac31a3079717b1acc0042536b147b053df41346f8658323505580e32` |
| `gsp_datoviz-0.2.0a1-py3-none-any.whl` | `841bea722ed25ba28658de2e5e7590228ffed7774a5cd1f9d0759152f5321058` |
| `vispy2-0.2.0a1-py3-none-any.whl` | `515870995ffd2fa37ce01f605ef61d7c695a41dcc11cbd266e30f157d67ed7eb` |

The full [qualification manifest](conformance/qualification/2026-10-05-pre-rc3.json) preserves
capture hashes, script hashes, projection evidence, runtime provenance, and source-state hashes.
Local wheels and captures are under `/tmp/gsp-audit-20261005.sauyiR/`.

The new pinned-main Linux workflow is prepared with Mesa/lavapipe and an explicit paired GSP ref;
it has not been executed on GitHub. Ordinary publication, native linked mouse navigation,
legends, general command-server/batch execution, comprehensive mesh/texel/glyph picking, and
the manual live-window review remain outside this gate. The next release gate is the actual RC3
runtime wheel, followed by the manual review. No commit, push, tag, or publication was performed.

## ADR-0036 multi-panel migration gate

Date: 2026-09-20

The accepted ADR-0036 migration replaces singular scene views with explicit panel-scoped view collections and exactly one attachment per visual. GSP commit `44f040fb1886ed8ad5e45a38b6dd699d4b688fde` and VisPy2 commit `19d163cf9d1a2b875ef380795740df31caaf82e2` were validated together.

| Gate | Result |
|---|---|
| Complete GSP source pytest | 831 passed |
| Strict mypy | 51 source files clean |
| Ruff and strict MkDocs | passed |
| VisPy2 source pytest | 129 passed |
| Fresh installed-wheel gallery set | 14 Matplotlib/Datoviz captures validated |
| Datoviz FACE ambiguity regression | native scene test passed; multi-visual FACE queries fail closed |

The gallery gate installed newly built `gsp-core`, `gsp-matplotlib`, `gsp-datoviz`, and `vispy2` wheels into an isolated project site. Datoviz itself came from the clean source checkout at `e0d7df24e21a39d4091cd4084f7a15d13efb7747`; this is not an exact Datoviz runtime-wheel claim. Headless GLFW initialization warnings did not prevent offscreen capture validation.

| Artifact | SHA-256 |
|---|---|
| `gsp_core-0.2.0a1-py3-none-any.whl` | `b31eb45f0f59f8a06699bf0026c41c5ccebd6b8051408892aa9261ee51ea4f15` |
| `gsp_matplotlib-0.2.0a1-py3-none-any.whl` | `fcfbbae7d0c24c66bef07022fbe5b733242b8bdea03ac9d45984ace0031f2f53` |
| `gsp_datoviz-0.2.0a1-py3-none-any.whl` | `a6e53da04bdb347cfd868f05c17025e150a47870629f03151b09c43eae27b7ac` |
| `vispy2-0.2.0a1-py3-none-any.whl` | `f856875606fdc3121d6fdbdc85703fe3a041d7ca34683e33e4aee8e2d633baa2` |

## M305 P038 canonical protocol refactor gate

Date: 2026-07-30

The unpublished P038 working tree replaces the singular panel viewport model with identity-only
panels, required versioned scene layout, per-panel resolved geometry, attachment-owned clipping,
and provider-neutral session capabilities. It deliberately provides no runtime aliases for the
superseded unpublished protocol.

| Gate | Result |
|---|---|
| Complete GSP source pytest | 802 passed |
| Strict mypy | 51 source files clean |
| Ruff | packages and conformance clean |
| JSON schema syntax | all P038 schemas valid |
| Fresh installed-wheel set with VisPy2 | 928 passed |
| Built distributions | `gsp-core`, `gsp-matplotlib`, `gsp-datoviz`, and `vispy2` wheels built and installed |

The installed-wheel gate used Matplotlib 3.11.1 and NumPy 2.5.1. Repository-local conformance
fixtures were supplied only as test data; all product imports resolved from the fresh environment.
`gsp-datoviz` remains a development-only artifact until an ordinary compatible Datoviz dependency
is available. No version, tag, push, publication, merge, or Datoviz source change was performed.

## M303 pre-release mechanical correction gate

Date: 2026-07-30

Committed GSP head: `aee00ca22f52b8168ab6d5e6ceb877b218452729`.

The intended first ordinary publication set is `gsp-core`, `gsp-matplotlib`, and VisPy2.
`gsp-datoviz` remains a separately built development artifact until a compatible Datoviz runtime
is ordinarily resolvable.

| Gate | Result |
|---|---|
| Complete GSP source pytest | 804 passed |
| Strict mypy | 51 source files clean |
| Ruff | packages and conformance clean |
| Three-package isolated qualification with VisPy2 | 628 passed, one Datoviz-only conformance module skipped |
| Wheel and sdist builds | all four projects built; Datoviz classified development-only |
| Twine | all eight wheel/sdist checks passed without warnings |
| Wheel contents | all four wheels passed |
| Licensing | SPDX `BSD-3-Clause` plus packaged LICENSE in every wheel |

Candidate wheel hashes:

| Artifact | SHA-256 |
|---|---|
| `gsp_core-0.2.0a1-py3-none-any.whl` | `82b4701800f798c0d9e98002727199ecbad4859433e9a6d063eb3f75e98c06ea` |
| `gsp_matplotlib-0.2.0a1-py3-none-any.whl` | `a04780d70dfc64648814ed0a74af29a736eef07214b634af032e667c7512268a` |
| development-only `gsp_datoviz-0.2.0a1-py3-none-any.whl` | `a940f23cc1c54b41fe204b11214396d1722f9fad7a876d01e5520e1fe2e8b83a` |

This gate performs no version, tag, push, or publication operation. P038 still blocks the
independent Panel and producer-capability protocol refactor.

## Original local bootstrap

Date: 2026-07-22

This unpublished `0.2.0a1` bootstrap was built from committed source and installed into isolated
virtual environments. Tests ran from `/tmp`, so imports resolved from installed wheels rather than
repository source trees.

| Combination | Result |
|---|---|
| `gsp-core` only | 167 tests; no provider imports; empty discovery result |
| `gsp-core` + `gsp-matplotlib` + `vispy2` | 126 adapter tests; local extra resolution passed |
| `gsp-core` + `gsp-datoviz` + `vispy2` | 150 adapter tests; local extra resolution passed |
| All four distributions | One unchanged VisPy2 scene rendered to PNG through both providers |

Strict mypy passes for 51 GSP source files and Ruff passes for all three distributions. Metadata
discovery is side-effect-free. Matplotlib and Datoviz provider modules, plus GSP and VisPy2, were
confirmed under the isolated environment's `site-packages` directory.

The Datoviz native gates used the explicit development source
`/Users/cyrille/GIT/Viz/datoviz` at commit
`be7f2a80354c25e85bab88c85f5ea7340975b569`. This is an RC3-oriented development checkpoint, not
an RC2 compatibility or publication claim. An ordinary Datoviz dependency remains blocked on a
compatible published artifact.

## S063 live View2D interaction qualification

On 2026-07-22, all four wheels were rebuilt after the live View2D synchronization changes and
installed into clean Python 3.13 environments outside both source repositories.

| Combination | Result |
|---|---|
| `gsp-core` only | 167 passed |
| `gsp-core` + `vispy2` only | 10 passed; semantic example passed |
| `gsp-core` + `gsp-matplotlib` + `vispy2` | 140 passed |
| `gsp-core` + `gsp-datoviz` + `vispy2` | 163 passed |
| GSP source workspace | 451 passed; strict mypy and Ruff passed |
| VisPy2 source | Strict mypy and Ruff passed |
| All four installed wheels | Matplotlib and Datoviz offscreen PNGs passed from `site-packages` imports |

Equivalent canonical pan actions produced equal provider ranges and revision transitions. Existing
Datoviz retained-navigation tests confirmed no unchanged visual-buffer upload, Texture2D nearest and
linear expectations remained exact, and controller callbacks unsubscribed on close. The project
owner manually accepted the same installed-wheel VisPy2 scene in both live windows: DATA points and
grid navigation remained synchronized while the NDC overlay stayed fixed.

## Artifact SHA-256

| Artifact | SHA-256 |
|---|---|
| `gsp_core-0.2.0a1-py3-none-any.whl` | `727ec6d12078b8abf2aa1f3eebc6373704eba6a2e17b5c98256c9e8f37e607cc` |
| `gsp_matplotlib-0.2.0a1-py3-none-any.whl` | `5935b2bb5845449d3ba63391c68d29492a89dd458ae224ead85f99e336eade6b` |
| `gsp_datoviz-0.2.0a1-py3-none-any.whl` | `675edf044d778b7d64bd66c38b39c54a63a1fe623405437ade70f69d2646d116` |
| `gsp_core-0.2.0a1.tar.gz` | `4fa75a4bce1b50f31443cc05e004a44cabe444b324956029aba38c7b30e2599c` |
| `gsp_matplotlib-0.2.0a1.tar.gz` | `d86b2a4df85588c42b2c7a8b7a94ce378621f301d60c46ac15a51234b2887bfc` |
| `gsp_datoviz-0.2.0a1.tar.gz` | `d59c9532bc68daa00626d484fba5e215e9841d99ee9cab5f88f928d2c95cb954` |
