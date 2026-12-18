# Verification harness

Proves that a change did not break the six kept pipelines: they must still build,
render the same pictures and not get slower. Everything runs unattended on
Windows (PowerShell 5.1, Python 3 with `numpy` and `Pillow`).

| CMake target | what it is | scene configs it runs |
|---|---|---|
| `seq_cylinder_proj` | CPU, SDL renderer | `package_default`, `loaded_1aga` |
| `fst_gpu_cylinders` | GLSL compute, version 1 | `package_552k`, `loaded_1aga`, `package_552k_occ` |
| `snd_gpu_cylinders` | GLSL compute, version 2 (billboards) | `package_552k`, `loaded_1aga`, `package_552k_occ` |
| `std_gpu_cull` | standard OpenGL pipeline | `package_552k`, `loaded_1aga`, `package_552k_occ` |
| `cuda_hybrid_binning_pipeline` | CUDA, tile binning by sort | `package_552k`, `loaded_1aga` |
| `cuda_outofcore_pipeline` | CUDA, out-of-core octree | `package_552k`, `loaded_1aga` |

## The workflow (3 commands)

```powershell
# 1. Build the six targets (Release, ninja-release preset). ~5 min the first time.
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1

# 2. Run the matrix (15 runs, ~20 min). Windows pop up on the desktop: that is expected.
powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_all.ps1 -OutDir out/verify

# 3. Compare with verification/baseline. Exit code 1 = regression; report in out/verify/report.md
python verification/compare.py out/verify
```

Subsets: `run_all.ps1 -OutDir out/v -Targets fst_gpu_cylinders,std_gpu_cull -Configs package_552k`.
One case: `run_one.ps1 -Target std_gpu_cull -Config package_552k -OutDir out/v`.
`compare.py` only judges the cases present in the run directory.

`build.ps1` works from any worktree (it initialises submodules when empty, imports the
Visual Studio environment itself, builds in `out/build/ninja-release` of that worktree and
writes `build_status.json`, which `compare.py` reads). `-Clean` wipes the build directory.
It also copies `assets/` into the build directory on every call: the CMake copy step only
runs when the folder is missing, so edited shaders would otherwise run stale.

## The GPU lock

The GPU is shared by several workers, and timings are meaningless if two apps render at
once. `run_one.ps1` therefore takes a global lock, `D:\Users\Escritorio\.rs-gpu-lock`,
by creating that directory (`mkdir` fails atomically if it exists), retries every 10 s, and
removes it afterwards, also on failure. **Builds do not need the lock**, but a build running
in parallel steals CPU: every result stores the CPU load before/after the run
(`cpu %` column of the report). If a timing regression shows up with a high CPU load, rerun
just that case. If a crashed worker left the lock behind and nothing is running, remove the directory by hand.

## What the apps do when run this way (hooks in shared code)

`src/ux/harness/harness.cpp` (declared in `include/ux/harness/harness.h`). Options come from
the command line or from `RS_<NAME>` environment variables. **Without any option the
applications behave exactly as before.** They are called from `AppOpenGL::update`
(`include/appSDLGL.h`),
`Benchmark::update`, `Profiler::updateProfiler` and `SceneConfigLoader::loadDefault`, so a
new executable that uses those classes gets them for free.

| option | effect |
|---|---|
| `--config <path>` | scene config instead of `assets/config/scene_config.json` (`RS_CONFIG`) |
| `--frames N` | **deterministic** mode: after the warm-up, time N frames whose camera poses are spread evenly over the whole benchmark path (the app's own path advances with the clock, so two runs would not draw the same poses); then exit |
| `--seconds S` | real-time mode: the benchmark path plays as usual, time S seconds, exit |
| `--warmup W` | untimed frames before every screenshot and before timing (60) |
| `--screenshot <file.bmp>` + `--poses 0,195,-1` | hold each checkpoint (negative counts from the end) for W frames, save the back buffer **without the UI**; the 2nd and later poses get `_p<k>` in the name |
| `--frame-csv <file>` | one line per timed frame: `frame,path_position,ms` (time between two presented frames) |
| `--vsync off\|keep` | unattended runs switch vsync off (default `off`), like the thesis measurements |
| `--toggle a,b` | flip these techniques while running, as their keys would: `spheres`, `cylinders`, `cylinder_caps`, `ambient_occlusion`, `ambient_occlusion_blur`, `outlines`, `occlusion_culling` |
| `--profiler 1` | start the application's own `Profiler` (CSV in `media/csv/...`) when timing starts |

`run_one.ps1` converts the BMPs to PNG. Poses `0,195,-1` are: inside the grid (first
checkpoint), the outermost orbit and the far corner. Checkpoint 195 exists in every scene
config used here (760 checkpoints in the package scenes, 240 in the molecule).

## Scene configs (`verification/configs`)

* `package_default` – the committed `assets/config/scene_config.json`. **It only renders
  1,000 spheres and 1,000 cylinders**: `PACKAGE_SCENE` builds `grid.width*height*depth` entities
  and the grid is 10x10x10; `sphere_count`/`cylinder_count` are only upper limits. Used for the CPU version.
* `package_552k` – grid 83x83x83, which yields exactly the intended 552,008 spheres / 519,767 cylinders.
* `package_552k_occ` – the same with `with_occlusion_culling: true` (fst, snd, std only).
* `loaded_1aga` – `LOADED_SCENE` with `assets/molecules/1AGA.mmtf` (a 3 KB structure: tiny).
* Every config has `timer_duration` 20 s (used only with `--profiler`). `cuda_outofcore` uses `hiz_probabilistic`.

## Reading the report / tolerances

`compare.py` fails (exit 1) when, for any baseline case: the target no longer builds or the run fails or
produces no output; the median frame time is more than `--max-median-pct` (5 %) above the baseline
**and** more than `--min-delta-ms` (0.05 ms) above it; or a screenshot differs in more pixels than allowed.

* The median tolerance of a case is `max(5 %, noise measured while making the baseline)`.
* A pixel differs when a channel is off by more than 8 (of 255). The allowed percentage of
  differing pixels was calibrated per image from the noise between baseline runs
  (`max(2*noise, noise+0.5)`); override with `--max-diff-pct`. Atomics in the compute
  rasterizers make a few pixels flip between identical runs, so exact equality is not required.
* Mean and p95 are reported but do not fail the run: the path crosses very slow poses (inside the
  grid) and fast ones, so the distribution is bimodal and the mean follows the slow tail.
* Pass several run directories (`compare.py out/a out/b`) to judge every case by its fastest run.
* Not every pipeline draws the same thing: `cuda_hybrid_binning_pipeline` renders cylinders only (its sphere pass is commented out) and
  `cuda_outofcore_pipeline` renders spheres only. That is the baseline.

To refresh the baseline after an intended change: build, run `run_all.ps1` twice (or more) on a quiet machine,
then `python verification/compare.py --make-baseline out/r1 out/r2`. It writes `summary.json`, `summary.md` and
`images/` into `verification/baseline/`. Keep the folder small (no raw CSVs).

## Baseline noise and facts

See `baseline/summary.md` (numbers) and the pull request that introduced this folder (discussion).
Facts about the code as found, not fixed here:

* With CUDA 13.3 and MSVC the two CUDA targets fail with `C1189: MSVC/cl.exe with traditional preprocessor`
  unless `-Xcompiler=/Zc:preprocessor` is passed; `build.ps1` does that through `CUDAFLAGS`.
* `CMakeLists.txt` calls `check_language(CUDA)` before `project()`, which hands an empty `CMAKE_MAKE_PROGRAM` to
  its sub-configure with the Ninja generator: CUDA is then silently turned off and the CUDA targets do not
  exist. `build.ps1` passes `-DCMAKE_MAKE_PROGRAM`.
* The apps never set a swap interval, so whether they are vsync-capped depends on the driver; unattended runs force it off.
* `snd_gpu_cylinders` writes its profiler CSV to `media/csv/scnd_parallel_w_cyl/...` and the hybrid-binning app to
  `media/csv/cuda_hybrid_binning/`; those folders are not created by CMake, so the Profiler silently drops the CSV
  unless they exist (`run_one.ps1` creates them).
* `neutrality.ps1 -Target <t> -Config <c>` compares the harness measurements with the application's own Profiler
  CSV (see the pull request for the result).

## Comparing the pipelines with each other

`compare.py` compares a run with its own baseline. `compare_pipelines.py` compares the
screenshots of the pipelines of one run with those of a reference pipeline
(`seq_cylinder_proj`, the CPU rasterizer, by default):

```powershell
python verification/compare_pipelines.py out/verify
python verification/compare_pipelines.py out/verify --reference std_gpu_cull --max-silhouette-pct 2
```

It also reads an images folder in the layout of `verification/baseline/images`. For every
config and shot it prints a markdown table with the **silhouette** difference (share of
pixels where "background or not" disagrees; background = the corner color of the reference)
and the **color** difference (share of pixels, foreground in both, with a channel off by more
than `--threshold`, default 16). The exit code is 0, or 1 only if `--max-silhouette-pct` is
given and exceeded. Needs `numpy` and `Pillow`.

## Expected differences from the baseline

The baseline was measured before the refactor. `compare.py` reports these differences, which are
corrections or known costs and not regressions:

* `std_gpu_cull` originally drew **no cylinders in any scene**: the cylinder shaders read the
  spheres from SSBO binding 6, where they were never bound. Its baseline times are for spheres
  only. With the cylinders removed from `package_552k` the original takes 1.64 ms and the
  current version 1.38 ms.
* `cuda_hybrid_binning_pipeline` and `cuda_outofcore_pipeline` cast rays through pixel centers
  instead of corners, which moves every edge by half a pixel.
* `seq_cylinder_proj` gives identical images. Its times vary a lot between runs, so compare it
  against the original built and run side by side: `package_default` takes the same (66.7 ms) and
  `loaded_1aga` about 0.7 ms more.
