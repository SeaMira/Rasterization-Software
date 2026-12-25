# Unit tests

CPU-only tests (CTest + [doctest](https://github.com/doctest/doctest) 2.4.12,
vendored in `third_party/`). They need no GPU, no window and no network, and run
in a few seconds. Each test compiles the module under test directly, so SDL,
OpenGL, chemfiles and CUDA are never linked.

## Build and run

From a VS developer prompt (`vcvars64.bat`) at the repository root:

```bat
cmake -S . -B out/build/tests -G "Visual Studio 17 2022"
cmake --build out/build/tests --config Release --target test_morton test_preprocessor test_preprocess_parts test_ellipsoids test_async_block_loader test_data_disk test_block_codec test_pool_codec test_block_file_io test_camera test_frustum_cull test_occlusion_cull test_scene_config_loader test_style test_param test_phone_message test_ray_intersection test_raycast test_prefetch test_checkpoint_file test_bvh_builder
ctest --test-dir out/build/tests -C Release --output-on-failure
```

Building everything (no `--target`) also builds the tests. Pass
`-DBUILD_TESTING=OFF` to leave them out.

The test binaries are in `out/build/tests/tests/bin/`; run one with
`--list-test-cases` or `--test-case="..."`.

## Skipped tests

Tests marked `doctest::skip()` document known bugs in application code (see the
comment above each one). Reproduce them with `--no-skip`.

## Adding a test

Create `test_<module>.cpp` and register it with `add_unit_test` in
`CMakeLists.txt`, listing the application sources it needs.

## Not covered without refactoring

Modules that need a window, a GL/CUDA context or chemfiles: `vis/`, `ui/`,
`appSDL*`, `streaming_manager`,
`molecule_loader`, and the scene generators in `src/scene`.

## Preprocessing benchmark

`ooc_preprocess_bench` (Windows, not part of `all`) times `ooc::preprocess` for one hierarchy and prints the
peak extra memory and the quality of the blocks (see `tests/bench/ooc_preprocess_bench.cpp`):

```bat
cmake --build out/build/tests --config Release --target ooc_preprocess_bench
ooc_preprocess_bench.exe atoms.bin bvh      & atoms.bin = raw float4 (x, y, z, radius)
ooc_preprocess_bench.exe "atoms.bin*20" octree
```
