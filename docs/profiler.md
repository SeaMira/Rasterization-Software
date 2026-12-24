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
python -m rastersoft_profiler route D:/somewhere/hybrid-1 route.json   # its measured frames, as a path for --route
python -m rastersoft_profiler nsight D:/somewhere/fst-1 --exports <capture folder>   # against a capture of Nsight Graphics
python -m rastersoft_profiler view D:/somewhere/hybrid-1 D:/somewhere/fst-1    # the viewer (pip install imgui-bundle)
```

The viewer is another program that reads finished sessions, also the old ones. Its views: passes, the timeline of one frame,
sensors, memory (by label over time, a map of what is alive at one moment, the change between two), SM, threads, and
several sessions side by side by point of the camera path. Its numbers are those of the commands above. Do not leave it open
while measuring: it draws on the same GPU.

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
* Nsight Graphics agrees with these times in OpenGL. For CUDA it only measures the first frame of a capture, counts the gaps
  between kernels, and gives the work of a CUDA graph to the next pass (log entry 34).
* `benchmark/nsight_analysis/pass_names.json` gives today's name of each pass of the thesis results. Record the hybrid and ooc
  with `--toggle cuda_graph` to see the same passes. After renaming a pass run `python verification/check_pass_names.py`.
* The rays of the OptiX pipeline are not recorded: CUPTI does not report `optixLaunch`. The pipeline shows its own timer.
* With CUDA, frames overlap on the GPU: the CUDA work of a frame begins while OpenGL is still finishing the one before. The
  GPU time of `(frame)` is the time between the ends of two frames, not how long the work of one frame took.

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

## Which core ran each group

`RS_PROFILE_SM=512` (MiB of room for the records; any other text means 256) also records, for every workgroup of the compute
shaders (snd, fst, std) and every block of the hybrid kernels, which SM ran it and when it started and ended:

```powershell
$env:RS_PROFILE = 'D:/somewhere/snd-sm'; $env:RS_PROFILE_SM = '512'
./bin/snd_parallel/gpu_cull/snd_gpu_cylinders.exe --config <scene.json> --frames 60 --warmup 10
python -m rastersoft_profiler sm --images D:/somewhere/img D:/somewhere/snd-sm
```

`sm` fails if a group is missing or appears twice. For each pass it gives `busy` (share of the GPU, all SMs, with a group
running), `imbalance` (the busiest SM over the average one), the median time of a group and `spread` (99th percentile over the
median). `--images` draws the cost of each group; in snd each group is a tile of the image.

* OpenGL needs nothing more: the shaders are rewritten when they are compiled.
* The hybrid kernels start with `PF_SM_KERNEL();` (`render/profiling_sm.cuh`). Those lines are compiled only with
  `verification/build.ps1 -ProfilerSm` (`-DRASTER_PROFILER_SM=ON`): compiled but not recording, they made `resolveKernel` 16 %
  slower. Use that build only to record by SM.
* Passes of a few microseconds get much slower while recording by SM (up to twice); long passes change less than 1 %. Take
  times from another run.
* When it closes, the profiler groups the SMs by their own clocks (very probably the GPCs: on the RTX 5070 Ti, 6 groups of
  10, 12, 12, 12, 12 and 12). The SM view of the viewer shows them together.

## Saved poses

F8, or the button of the section "Saved poses", adds the current pose to `media/checkpoints.csv` in any pipeline. It needs
no profiler. `--checkpoints <file>` makes that file the camera path, so every pipeline can be measured from the same places;
all the options of the harness (`--frames`, `--poses`, `--hold`...) count its poses from 0.

## Camera paths and captures

With the profiler (`include/render/profiling_navigation.h`) the camera can also follow a path of the profiler:

| Option or key | What it does |
|---|---|
| `--curve catmull_rom` | Joins the checkpoints (of the scene, `--checkpoints` or `--route`) with a smooth curve that passes through each one, at constant speed: `--frames N` gives N steps of the same length. Without it the camera goes in straight lines, each segment in the same number of frames, as always |
| `--route <path.json>` | The camera path, from a file of the profiler (`docs/formato.md` there): each point may also carry the field of view and the frame of the molecular dynamics |
| F8 | Also adds the pose, its field of view and the frame of the dynamics to `media/checkpoints.json`, a path for `--route` |
| F9 | Starts and stops recording every frame into `media/routes/route_<n>.json` |
| `--record-route <path.json>` | Saves the poses of the timed frames. `--route` with that file and `--frames <points - 1>` shows them again frame by frame |
| `--capture color,depth,id` | What each `--screenshot` saves: the BMP, and the view depth (float32) and the entity ids (uint32) as NumPy files next to it (`shot_depth.npy`, `shot_id.npy`) |

A path that names frames of the molecular dynamics moves the atoms to them, if the scene was loaded from a file with several
frames. To compare pipelines keep that frame fixed: reading it costs time.

Reading images back costs time too. Every capture is inside `PF_CAPTURE()`, which marks its frame in `frames.csv`
(`captured`); `summary` fails if a measured frame has one. The screenshots of the harness happen before the timed frames,
so they never do; still, measure time and capture images in separate runs, as the proposal of the profiler says.

## Adding a mark

```cpp
#include "render/profiling.h"

PF_GL("Clear");   // PF_GL, PF_CUDA or PF_CPU: until the end of the block
```

The name must be a string literal, and the mark must be alone on its line. `PF_CAPTURE();` goes around any read of an
image back from the GPU. `PF_VALUE("name", number);` records a number
that changes with time. `dispatchComputeShaderWithLabel` and the
NVTX ranges of the CUDA pipelines already contain one.

## Cost

| State | What is left in the program |
|---|---|
| `RASTER_PROFILER=OFF` (default) | Nothing: `python verification/check_profiler_off.py` compares the object files with those of a copy without marks, byte by byte (for the CUDA files that nvcc never compiles twice the same, their machine code) |
| `ON`, without `RS_PROFILE` | One flag read at each end of a mark |
| `ON`, with `RS_PROFILE` | A thread that reads the sensors (not noticeable). OpenGL: two GPU clock queries per pass. CUDA: CUPTI, which adds from 0.01 ms (out-of-core) to 0.2 ms (hybrid) |
| `RS_PROFILE_SM` | Each group writes 48 bytes at its end and waits at one barrier at its beginning: +0.6 % in a frame of snd, +3.8 % in the hybrid, up to twice in passes of a few microseconds |
