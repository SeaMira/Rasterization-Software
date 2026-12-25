# Verification harness

Proves that a change did not break the six kept pipelines (and the optional OptiX one): they must still build,
render the same pictures and not get slower. Everything runs unattended on
Windows (PowerShell 5.1, Python 3 with `numpy` and `Pillow`).

| CMake target | what it is | scene configs it runs |
|---|---|---|
| `seq_cylinder_proj` | CPU, SDL renderer | `package_default`, `loaded_1aga` |
| `fst_gpu_cylinders` | GLSL compute, version 1 | `package_552k`, `loaded_1aga`, `package_552k_occ` |
| `snd_gpu_cylinders` | GLSL compute, version 2 (billboards) | `package_552k`, `loaded_1aga`, `package_552k_occ` |
| `std_gpu_cull` | standard OpenGL pipeline | `package_552k`, `loaded_1aga`, `package_552k_occ` |
| `cuda_hybrid_binning_pipeline` | CUDA, tile binning by sort | `package_552k`, `loaded_1aga` |
| `cuda_outofcore_pipeline` | CUDA, out-of-core octree | `package_552k`, `loaded_1aga`, `package_552k_ooc_{none,hiz,evict}` |
| `cuda_optix_pipeline` | CUDA, ray tracing on the RT cores (OptiX). **Optional**: only built with `build.ps1 -Optix`; `run_one.ps1` prints `SKIP` and succeeds when it is not built | `package_552k`, `loaded_1aga` |

## The workflow (3 commands)

```powershell
# 1. Build the six targets (Release, ninja-release preset). ~5 min the first time.
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1

# 2. Run the matrix (18 runs). Windows pop up on the desktop: that is expected.
powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_all.ps1 -OutDir out/verify

# 3. Compare with verification/baseline. Exit code 1 = regression; report in out/verify/report.md
python verification/compare.py out/verify
```

`build.ps1 -Optix` also builds `cuda_optix_pipeline` (the first time it downloads the OptiX headers). It has no
baseline: `compare.py` ignores it, and its pictures are compared with the binning ones, see below. The native
primitives are chosen with `-ExtraArgs '--builtin-spheres','--builtin-cylinders'` (or `RS_BUILTIN_SPHERES=1`, `RS_BUILTIN_CYLINDERS=1`).

`build.ps1 -Profiler` builds with the profiler connected (`docs/profiler.md`). After a build without it,
`python verification/check_profiler_off.py` proves that the marks left no trace in the object files. It needs no GPU and
takes about half a minute.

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
| `--path A,B` | with `--frames`: time only the part of the path from checkpoint A to B, which makes a slow camera |
| `--checkpoints <file.csv>` | follow the poses of this file (saved with F8, see `docs/profiler.md`) instead of the path of the scene |
| `--pose-step D` | with `--poses`: reach every checkpoint moving D checkpoints per frame, so the screenshot shows a moving camera (what occlusion culling with last frame's depth gets wrong) |
| `--hold C` + `--hold-step D` | with `--frames`: time checkpoint C with a still camera, or alternating between C and C + D. Comparing both shows whether a still camera costs more than a moving one |
| `--warmup W` | untimed frames before every screenshot and before timing (60) |
| `--screenshot <file.bmp>` + `--poses 0,195,-1` | hold each checkpoint (negative counts from the end) for W frames, save the back buffer **without the UI**; the 2nd and later poses get `_p<k>` in the name |
| `--frame-csv <file>` | one line per timed frame: `frame,path_position,ms` (time between two presented frames) |
| `--vsync off\|keep` | unattended runs switch vsync off (default `off`), like the thesis measurements |
| `--toggle a,b` | flip these techniques while running, as their keys would: `spheres`, `cylinders`, `cylinder_caps`, `ambient_occlusion`, `ambient_occlusion_blur`, `outlines`, `occlusion_culling`, `trajectory` (plays a multi-frame file, one step per drawn frame), and the options that a version declares in `Renderer::params()`, by name (`x` flips it or goes to its next choice, `x=value` sets it): `hierarchy`, `occlusion=<method>`, `prefetch`, `stream_priorities`, `near_tiles`, `exact_box`, `depth_first`, `proxy_occlusion`, `stand_ins`, `prefetch_around`, `disk=<S:\|auto>`, `visibility_threshold=<x>`, `compact_blocks`, `read_together=<n>`, `proxies=<ellipsoids\|spheres>`, `ellipsoids_per_block=<n>`, `lod_area=<x>`, `compact_pool` (these eighteen only out-of-core; `disk` needs `data_dir` `auto` and is remembered in `ooc_disk.txt`) and for the two CUDA pipelines `cuda_graph` (on by default; pass `--cuda-graph` or `--cuda-graph 0` as extra arguments to choose) |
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
* `package_552k_ooc_none`, `_ooc_hiz` – the same scene without occlusion culling and with plain `hiz`
  (`package_552k` uses `hiz_two_phase`, the default). `_ooc_hiz_probabilistic` is the old default.
* `*_octree` – the same configs with `outofcore.hierarchy: "octree"` (the original builder). Without the key the
  hierarchy is `bvh`.
* `loaded_3j3q`, `loaded_4v6x` – the HIV capsid (2.44 M atoms) and a ribosome (238 k) in `space_filling`. They need
  `3J3Q.cif.gz` / `4V6X.cif.gz` (mmCIF from the PDB) in `assets/molecules` of the build directory; the files are not in the
  repository. `loaded_3j3q_far` has 12 orbits (`interleave_z`, `radius_factor` 12): poses 195, 339, 531 are at about 5, 8 and
  12 scene radii.
* `package_552k_ooc_evict` – a pool of 256 blocks, far fewer than the scene has, so blocks are evicted all the time.
  Every other config fits in memory and never evicts. Blocks are dropped when the visible set does not fit, so the
  picture may have holes: it is here to exercise the streaming, not as a reference of the scene.
* `free_ends` – `loaded_1aga` with cylinders of radius 0.8, thicker than the atoms, so that the ends and the sides of the bonds
  are visible (caps, and the round ends of the OptiX curves). Not part of the matrix.
* Every config has `timer_duration` 20 s (used only with `--profiler`). `cuda_outofcore` uses `hiz_two_phase`.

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
* Not every pipeline draws the same thing: `cuda_outofcore_pipeline` renders spheres only. Do not compare its
  times with those of the other pipelines here; use `run_comparable.ps1`.

To refresh the baseline after an intended change: build, run `run_all.ps1` twice (or more) on a quiet machine,
then `python verification/compare.py --make-baseline out/r1 out/r2`. It writes `summary.json`, `summary.md` and
`images/` into `verification/baseline/`. Keep the folder small (no raw CSVs).

## Baseline noise and facts

See `baseline/summary.md` (numbers) and the pull request that introduced this folder (discussion).
Facts about the code as found, not fixed here:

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

## Comparing the frame times of the pipelines with each other

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_comparable.ps1 -OutDir out/comparable
python verification/comparable_report.py out/comparable
```

Every pipeline draws the same primitives: the group `spheres` has cylinders switched off everywhere, so that
out-of-core can take part, and the group `both` leaves out-of-core out. The passes are interleaved. The report gives
the median, mean and p95 of each case and how much the median moved between passes.

## Out-of-core occlusion

Occlusion culling may not remove anything that is visible. `check_ooc_occlusion.py` counts the pixels that the run
without occlusion culling covers and the others leave empty, and exits with 1 above 0.05 %. With a still camera `hiz`
and `hiz_two_phase` must pass; with `--poses 60,120 --pose-step 0.5` (a moving camera) `hiz` fails:

```powershell
python verification/check_ooc_occlusion.py out/verify --configs package_552k_ooc_hiz package_552k
```

## The baseline

It was measured with all six pipelines on the common core and with the out-of-core occlusion fix. The baseline of the
original applications, from before the refactor, is in the history (`git show 1d16c57:verification/baseline/summary.md`).
