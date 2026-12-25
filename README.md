# Rasterization-Software

GPU software rasterizer for interactive molecular visualization.

The goal is to render scenes with a massive number of elements in real time without relying on the hardware
rasterization pipeline. Atoms are drawn as spheres and bonds as cylinders. Each primitive is projected to its
screen-space bounding box and then ray-cast inside it to obtain depth and normal per pixel. Frustum culling tests
every entity against the camera planes, and occlusion culling uses a hierarchical z-buffer (Hi-Z) built as a mipmap
of the depth buffer. Molecules are loaded from chemistry files with chemfiles; synthetic grid and packed scenes are
also supported.

## Versions

| Target | Executable (under `bin/`) |
| --- | --- |
| `seq_cylinder_proj` | `sequential/cylinder_projection_cpu` |
| `fst_gpu_cylinders` | `fst_parallel/gpu_cull/fst_gpu_cylinders` |
| `snd_gpu_cylinders` | `snd_parallel/gpu_cull/snd_gpu_cylinders` |
| `std_gpu_cull` | `standard/gpu_cull/std_gpu_cull` |
| `cuda_hybrid_binning_pipeline` | `cuda_hybrid_binning/cuda_hybrid_binning_pipeline` |
| `cuda_outofcore_pipeline` | `cuda_outofcore/cuda_outofcore_pipeline` |

### Sequential CPU (`seq_cylinder_proj`)

Reference implementation on the CPU (SDL renderer, OpenMP). It projects and ray-casts spheres and cylinders one
entity at a time, with optional Hi-Z occlusion culling. It is used for debugging and for trying algorithms with full
control over every step.

### First parallel version (`fst_gpu_cylinders`)

OpenGL compute shaders with one thread per entity. Each invocation culls its entity on the GPU and rasterizes it over
its whole bounding box. Because several threads may write the same pixel, depth testing and color writes are resolved
with atomic operations.

### Second parallel version (`snd_gpu_cylinders`)

OpenGL compute shaders in two stages. The first stage (one thread per entity) culls and extracts the screen-space
bounding box and projection data into a buffer. The second stage (one thread per pixel) tests each pixel against those
boxes, casts the ray and shades the nearest hit.

### Standard pipeline baseline (`std_gpu_cull`)

Baseline that uses the standard OpenGL pipeline (vertex, geometry and fragment shaders) to draw ray-cast impostors,
with frustum culling and optional Hi-Z occlusion culling in compute shaders.

### CUDA hybrid tile binning (`cuda_hybrid_binning_pipeline`)

CUDA kernels with OpenGL interop. Entities are culled and classified as small or large by the size of their bounding
box. Small entities are rasterized directly. Large ones are binned into screen tiles by generating (tile, entity)
pairs, sorting them with CUB radix sort and computing per-tile ranges with run-length encoding, and are then
rasterized tile by tile.

### CUDA graphs (both CUDA versions)

Optional: **on by default in the binning, off in the out-of-core**. Switched at run time with the "CUDA graph (no host
sync)" checkbox, or chosen at the start with `--cuda-graph` / `--cuda-graph 0` (`RS_CUDA_GRAPH=1` / `0`). The stream version needs one host synchronization per frame because a
count produced on the GPU (pairs in the binning, visible blocks in the out-of-core) sizes the CUB sort and the
launches that follow. With the option on, that part of the frame is one CUDA graph: the stages are captured once
per power-of-two size and a conditional switch node picks the one that fits the device-side count, so the host
neither waits nor launches the stages one by one. The pictures are the same as in the stream version; see the
pull request that introduced it for the measurements and the limits (the binning counters lag by a frame or
two, so a pair buffer that overflows is grown a frame or two late).
The graph code needs separable compilation (`cudaGraphSetConditional` is a device runtime function).

### Out-of-core (`cuda_outofcore_pipeline`)

CUDA pipeline for atom datasets larger than VRAM. Atoms are sorted in Morton order into fixed-size blocks organized
in an octree. Each frame, blocks are culled against the frustum and by probabilistic / Hi-Z occlusion, and the missing
ones are streamed from disk into an LRU block pool. See
[executables/cuda_outofcore/README.md](executables/cuda_outofcore/README.md) for the design and file format.

### OptiX ray tracing baseline (`cuda_optix_pipeline`, optional)

The scene in OptiX acceleration structures and one primary ray per pixel, traversed by the RT cores. It writes the
same visibility buffer as the tile binning and shades it with the same code, so both can be compared stage by stage
(`RS_STAGE_TIMES=N` prints the GPU time of the visibility stage of this pipeline and of the binning one). Spheres and
cylinders are switched independently between two modes, at run time (checkboxes) or at start (`--builtin-spheres`,
`--builtin-cylinders`, or `RS_BUILTIN_SPHERES=1`, `RS_BUILTIN_CYLINDERS=1`); switching rebuilds the structures:

* **custom** (default): boxes with an intersection program that calls the functions of the rasterizers
  (`kernels/common/raycast.cuh`), so the picture is the one of the binning pipeline except for the thin-primitive
  widening, which the boxes do not have.
* **built-in**: OptiX's spheres, and its round linear curves for the cylinders, which RTX 50 GPUs intersect in
  hardware. A curve is a capsule (round ends, and `cylinder_caps` has no effect); the pixels are shaded with the capsule
  and the true radius, which is what was hit.

The first build prints its time and memory to the log. Off by default: configure with `-DBUILD_OPTIX_VERSION=ON`
(`verification/build.ps1 -Optix`), which downloads the [OptiX headers](https://github.com/NVIDIA/optix-dev) (NVIDIA
license) and needs driver R590 or newer. See [executables/cuda_optix/README.md](executables/cuda_optix/README.md).

### All of them in one window (`molecular_viewer`)

A viewer with dockable panels that holds every version above and switches between them without losing the scene or the
camera. The separate programs are the ones to measure with. See [docs/molecular_viewer.md](docs/molecular_viewer.md).

## Requirements

* A C++20 compiler and CMake 3.20 or newer (developed on Windows 10 with Visual Studio 2022 / MSVC).
* Ninja for the `ninja-release` preset.
* A GPU with OpenGL compute shader support.
* The CUDA Toolkit (developed with 13.3) and an NVIDIA GPU for the two CUDA versions. They are skipped
  automatically if CUDA is not found.

Libraries used: SDL3, GLM, ImGui and chemfiles (git submodules in `extern/`), GLAD (vendored) and OpenMP.
For the phone page of the viewer, CMake downloads cpp-httplib and QR-Code-generator (both MIT), and for its video the header of NVENC (MIT) and libdatachannel (MPL-2.0, a DLL without changes).

## Build

```
git clone https://github.com/SeaMira/Rasterization-Software.git
cd Rasterization-Software
git submodule update --init --recursive
```

On Windows, run the following from a Visual Studio developer prompt (for example "x64 Native Tools Command Prompt for
VS 2022", or after calling `vcvars64.bat`), so that `cl` and `ninja` are available:

```
cmake --preset ninja-release
cmake --build out/build/ninja-release
```

To generate a Visual Studio solution instead:

```
cmake --preset vs-release
cmake --build out/build/vs-release --config Release
```

Each version can be switched off with `BUILD_SEQUENTIAL_VERSION`, `BUILD_FST_PARALLEL_VERSION`,
`BUILD_SND_PARALLEL_VERSION`, `BUILD_STANDARD_VERSION` and `BUILD_CUDA_VERSION` (both CUDA targets). The CUDA
architectures are set with `CUDA_ARCH`.

`RASTER_PROFILER=ON` connects the profiler, which is off by default and then leaves no trace in the programs: see
[docs/profiler.md](docs/profiler.md).

## Run

Assets are copied into the build directory and loaded with relative paths, so run the executables from there:

```
cd out/build/ninja-release
bin\cuda_hybrid_binning\cuda_hybrid_binning_pipeline.exe
```

The scene, resolution, occlusion culling, benchmark and out-of-core parameters are read from
`assets/config/scene_config.json` (relative to the working directory). `scene.type` is `LOADED_SCENE`, `GRID_SCENE`
or `PACKAGE_SCENE`. Pass `-v` to `cuda_outofcore_pipeline` to print the octree construction.

## Verification

[`verification/`](verification/README.md) contains the scripts that build the six targets, run them and compare
images and frame times against a committed baseline. Run it before publishing changes; its README documents the
commands and tolerances.

## Repository layout

| Path | Contents |
| --- | --- |
| `executables/` | One folder per version |
| `kernels/` | CUDA kernels (`hybrid_binning`, `outofcore`) |
| `assets/` | Shaders, scene configuration and molecules |
| `include/`, `src/` | Shared code (camera, UI, visualization, loaders, out-of-core) |
| `verification/` | Regression harness |
| `benchmark/` | Performance analysis notebooks |
| `docs/` | Archived notes |
