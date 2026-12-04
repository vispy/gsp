# gsp-datoviz

Datoviz v0.4 GPU provider for GSP. The first alpha is planned to launch with `gsp-core`, `gsp-matplotlib`, VisPy2 and final Datoviz v0.4. The packages are currently unpublished.

The adapter declares `gsp-core==0.2.0a1` and `datoviz>=0.4.0rc3,<0.5`. Until a compatible runtime is published, install the adapter and the exact candidate Datoviz wheel together. Local qualification does not publish or freeze either package. See [release readiness](../../docs/release-readiness.md).

Ordinary imports use the installed Datoviz runtime. Source development requires an explicit `GSP_DATOVIZ_SOURCE=/path/to/datoviz`; a sibling checkout cannot silently override an installed wheel. Metadata-only backend discovery creates no native resources.
