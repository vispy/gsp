# GSP website

The editable sources are `docs/*.md`, `docs/specification/*.md`,
`docs/stylesheets/gsp.css`, `website/overrides/main.html`, `website/hooks.py`, and
`mkdocs.yml`. The homepage uses the existing Markdown unchanged. The theme shares
VisPy2's locally served Inter, Manrope, JetBrains Mono and navy/teal palette.
Font licenses accompany the font files in `website/overrides/assets/fonts/`.

From the GSP repository, using an environment with MkDocs 1.6.1 and
mkdocs-material 9.7.7:

```sh
.venv/bin/python website/build.py --output site
python -m http.server 8296 --bind 127.0.0.1 --directory site
```

The build is strict, externalizes executable initialization scripts and checks
local links/anchors, images and requirement ID coverage. Search remains the
standard local MkDocs index/worker. JSON configuration is inert data, not an
inline executable script. There are no CDN font requests or GitHub source-widget
requests. Existing specification paths and headings remain unchanged.

To stage the private review whitepaper, explicitly opt in:

```sh
.venv/bin/python website/build.py --output /tmp/gsp-private-review \
  --private-whitepaper ../qualification/rehearsal-20261217/launch/paper/gsp-whitepaper.pdf
```

The paper and Whitepaper navigation item appear only in that opt-in build. Do not
publish this private preview. A public build always clears inherited paper opt-in.

`docs/user-guide.md`, `concepts.md`, `developer-guide.md` and `reference.md` are
included in Docs navigation when they exist. `examples.md` replaces the generated
example page when it lands. Until then the generated example reuses the actual
homepage scene code and paired backend images. No demonstrations are fabricated.
Keep the homepage's `gsp-flow` and `gsp-outputs` classes and existing headings when
editing its Markdown; they provide the diagram, gallery and permanent anchors.

The output is compatible with `vispy2/website/gsp-docs.mjs`. It uses local
`assets/**/*.{png,svg,woff2,js}`, `stylesheets/*.css`, HTML pages and
`search/search_index.json`. Private staging additionally needs PDF assets allowed
by that embedder; font license text files should also accompany mirrored fonts.
`website/audit.py OUTPUT` is an offline audit; it does not contact external links.
