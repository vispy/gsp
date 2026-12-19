# gsp-datoviz

Published on **19 December 2026** as part of the coordinated GSP **1.0.0a1**,
VisPy2 **2.0.0a1** and Datoviz **0.4.0rc4** release.

Render [GSP](https://github.com/vispy/gsp) scenes on the GPU with [Datoviz](https://datoviz.org/). Use this adapter for interactive desktop windows and PNG output. You need a Vulkan driver.

## Install

```console
python -m pip install "gsp-datoviz==1.0.0a1" "datoviz==0.4.0rc4"
```

This installs the matching `gsp-core` package. In a GSP session, select the `datoviz` backend. To build plots with [VisPy2](https://github.com/vispy/vispy2), install `vispy2[datoviz]==2.0.0a1`.

## Runtime selection

The adapter uses the installed Datoviz runtime by default. To work on Datoviz itself, set `GSP_DATOVIZ_SOURCE` to the path of your Datoviz checkout. A neighboring checkout has no effect unless you select it explicitly.
