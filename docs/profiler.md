# Profiler

Every pipeline marks its passes with the macros of `include/render/profiling.h`. The marks are read by
[rastersoft-profiler](https://github.com/SeaMira/rastersoft-profiler), a separate (private) repository that CMake downloads
only when it is asked for. It measures the GPU time of every OpenGL pass and of every CUDA kernel, copy and fill, next to the
CPU time of the marks and the camera pose of each frame. It also records every allocation and reads the sensors of the GPU.

## Use

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Profiler
cd out/build/ninja-release
$env:RS_PROFILE = 'D:/somewhere/hybrid-1'
./bin/cuda_hybrid_binning/cuda_hybrid_binning_pipeline.exe --config <scene.json> --frames 480
```

`RS_PROFILE` is the folder to write when the program closes; without it nothing is recorded. Read it with the Python package
of the profiler (`pip install <rastersoft-profiler>/python`, or add that folder to `PYTHONPATH`):

```bash
python -m rastersoft_profiler summary --kernels D:/somewhere/hybrid-1   # time of each pass and kernel
python -m rastersoft_profiler summary D:/somewhere/hybrid-1 D:/somewhere/hybrid-2   # several launches of the same run
python -m rastersoft_profiler memory D:/somewhere/hybrid-1    # memory of each label, and what was never freed
python -m rastersoft_profiler values D:/somewhere/hybrid-1    # how busy the GPU was, clocks, power, block pool
python -m rastersoft_profiler trace D:/somewhere/hybrid-1     # trace.json, for https://ui.perfetto.dev
python -m rastersoft_profiler poses D:/somewhere/hybrid-1 D:/somewhere/fst-1   # did both draw the same poses?
```

`--warmup` frames and screenshots are recorded but do not count (`measured` = 0). In an interactive run every frame counts.

To work on both repositories at once, add
`-DFETCHCONTENT_SOURCE_DIR_RASTERSOFT_PROFILER=<folder of rastersoft-profiler>`. Otherwise `cmake/Profiler.cmake` fixes the
exact commit.

## Reading the numbers

* **Frame time while CUDA is recorded is not the real one**: NVIDIA's library (CUPTI) adds CPU work to every launch. Take the
  time of a frame from a run without `RS_PROFILE`, and the time of passes and kernels from the recorded one.
* `cpu_ms` is how long the CPU took to *ask* for the work. `gpu_ms` is the work.
* `Blit Framebuffer` includes waiting for the window system, and in the CUDA pipelines also the change from CUDA to OpenGL.
  In small scenes it is longer than the drawing itself.
* CUDA is recorded from the tenth frame on: use `--warmup 10` or more. A graph with conditional nodes built later (changing
  the occlusion mode or the size of the window while recording) loses the kernels inside them, and the profiler says so.
* The rays of the OptiX pipeline are not recorded: CUPTI does not report `optixLaunch`. The pipeline shows its own timer.

## Memory and sensors

* Allocations need no mark. OpenGL is seen through `PF_GL_LOADER` (`include/appSDLGL.h`). A file that calls `cudaMalloc`,
  `cudaHostAlloc` or `cudaMallocArray`, or frees what they give, must include `render/profiling_cuda.h`.
* `PF_MEMORY("screen");` names what is allocated until the end of the block; the innermost one wins. The labels are `scene`,
  `screen`, `counters`, `effects`, and those of each pipeline (`binning`, `block pool`, `staging`, `hierarchy`,
  `acceleration structures`, `pipeline`).
* `memory` fails if something was never freed. `unexplained` is what the process takes in the GPU and nobody allocated here: the
  context (some 170 MiB with CUDA), the window, ImGui, OptiX, and 12 MiB of CUPTI itself.
* `gpu_busy_pct` near 100 says that something was running, perhaps in one core. `sm_busy_pct` says how many cores worked. Both are
  averages of 200 ms of the **whole** GPU: close other programs, and record for two seconds or more.
* The out-of-core pipeline adds its block pool in each frame: `ooc_blocks_wanted` (after culling), `ooc_blocks_missing` (wanted but
  not in the pool, so not drawn), `ooc_blocks_resident`, and the totals of blocks uploaded, evicted, dropped and prefetched. The
  hit rate is 1 − missing / wanted. They are known one to three frames after the frame they describe.

## Saved poses

F8, or the button of the section "Saved poses", adds the current pose to `media/checkpoints.csv` in any pipeline. It needs
no profiler. `--checkpoints <file>` makes that file the camera path, so every pipeline can be measured from the same places;
all the options of the harness (`--frames`, `--poses`, `--hold`...) count its poses from 0.

## Adding a mark

```cpp
#include "render/profiling.h"

PF_GL("Clear");   // PF_GL, PF_CUDA or PF_CPU: until the end of the block
```

The name must be a string literal, and the mark must be alone on its line. `PF_VALUE("name", number);` records a number
that changes with time. `dispatchComputeShaderWithLabel` and the
NVTX ranges of the CUDA pipelines already contain one.

## Cost

| State | What is left in the program |
|---|---|
| `RASTER_PROFILER=OFF` (default) | Nothing: `python verification/check_profiler_off.py` compares the object files with those of a copy without marks, byte by byte |
| `ON`, without `RS_PROFILE` | One flag read at each end of a mark |
| `ON`, with `RS_PROFILE` | A thread that reads the sensors (not noticeable). OpenGL: two GPU clock queries per pass. CUDA: CUPTI, which adds from 0.01 ms (out-of-core) to 0.2 ms (hybrid) |
