# gsp-datoviz

Datoviz v0.4 GPU provider for GSP. The December alpha targets Datoviz RC4 alongside `gsp-core`, `gsp-matplotlib` and VisPy2. The January launch and final Datoviz v0.4 require separate acceptance. The packages are currently unpublished.

The adapter declares `gsp-core==1.0.0a1` and `datoviz>=0.4.0rc4,<0.5`. Until a compatible runtime is published, install the adapter and the exact candidate Datoviz wheel together. Local qualification does not publish or freeze either package. See [release readiness](../../docs/release-readiness.md).

Ordinary imports use the installed Datoviz runtime. Source development requires an explicit `GSP_DATOVIZ_SOURCE=/path/to/datoviz`; a sibling checkout cannot silently override an installed wheel. Metadata-only backend discovery creates no native resources.
