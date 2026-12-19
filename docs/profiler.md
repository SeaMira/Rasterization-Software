# Profiler

Every pipeline marks its passes with the macros of `include/render/profiling.h`. The marks are read by
[rastersoft-profiler](https://github.com/SeaMira/rastersoft-profiler), a separate (private) repository that CMake downloads
only when it is asked for. For now a mark records **CPU** time; GPU time per pass is the next step there.

## Use

```bash
cmake --preset ninja-release -DRASTER_PROFILER=ON
cmake --build out/build/ninja-release
```

Set `RS_PROFILE` to a folder and run any pipeline from the build directory. When it closes it writes
`<folder>/scopes.csv`, one line per pass and frame, including the warmup frames of the harness. Without `RS_PROFILE`
nothing is recorded.

To work on both repositories at once, add
`-DFETCHCONTENT_SOURCE_DIR_RASTERSOFT_PROFILER=<folder of rastersoft-profiler>`. Otherwise `cmake/Profiler.cmake` fixes the
exact commit.

## Adding a mark

```cpp
#include "render/profiling.h"

PF_GL("Clear");   // PF_GL, PF_CUDA or PF_CPU: until the end of the block
```

The name must be a string literal, and the mark must be alone on its line. `dispatchComputeShaderWithLabel` and the
NVTX ranges of the CUDA pipelines already contain one.

## Cost

| State | What is left in the program |
|---|---|
| `RASTER_PROFILER=OFF` (default) | Nothing: `python verification/check_profiler_off.py` compares the object files with those of a copy without marks, byte by byte |
| `ON`, without `RS_PROFILE` | One flag read at each end of a mark |
| `ON`, with `RS_PROFILE` | Two clock reads and one record per mark |
