# cuda_optix: ray tracing on the RT cores

`cuda_optix_pipeline` finds the visible primitive of every pixel with OptiX 9.1 instead of rasterizing, and shades it
with the same code as the tile binning. It is optional (`verification/build.ps1 -Optix`, or `-DBUILD_OPTIX_VERSION=ON`)
and the other targets do not depend on it. The long explanation, the method and all the numbers are in
[docs/bitacora/03-optix.md](../../docs/bitacora/03-optix.md).

## Frame

1. `optixLaunch`: one primary ray per pixel (`kernels/optix/programs.cu`). The closest hit writes
   `view depth << 32 | primitive id`, the visibility word of the rasterizers (`kernels/common/raycast.cuh`).
2. `launchRayResolve` (`kernels/optix/resolve.cu`): the same `rc::resolvePixel` as the binning, told which primitives
   were intersected natively.

Structures: one GAS of spheres and one GAS of cylinders under one IAS. The instance mask switches spheres and cylinders
without touching the structures.

## Modes (independent, switch at run time, switching rebuilds)

| | custom (default) | built-in |
|---|---|---|
| spheres | boxes + intersection program (`rc::intersectSphere`) | OptiX spheres (`--builtin-spheres`, `RS_BUILTIN_SPHERES=1`) |
| cylinders | boxes + intersection program (`rc::intersectCylinder[Capped]`) | OptiX round linear curves = capsules (`--builtin-cylinders`, `RS_BUILTIN_CYLINDERS=1`) |

* Built-in primitives have no widening of thin primitives (`rc::effectiveSphereRadius`/`effectiveCylinderRadius`), and
  the custom boxes are built with the true radius, so the widening is not applied to the boxes (it is in the custom intersection programs, but the boxes decide first).
  An experiment measured that at the poses 0, 195 and -1 of the verification scenes no primitive is thin enough for it to matter.
* Linear curves only have round ends (`OPTIX_CURVE_ENDCAP_ON` is not valid for linear curves): `cylinder_caps` has no effect
  on them, and a bond whose end is not inside an atom looks different from the cylinder. The resolve pass rebuilds the
  hit as a capsule with the true radius.
* Environment: `RS_STAGE_TIMES=N` (GPU time of the visibility stage, also in the binning), `RS_OPTIX_VALIDATION=1`
  (OptiX validation mode ALL, slow), `RS_OPTIX_UPDATE_BENCH=1` (times a rebuild with updates allowed and a refit at load).
* `updateSpheres` (trajectory playback): the first call rebuilds with `ALLOW_UPDATE` (the structures get bigger), the
  next ones refit in place. Off, nothing of this costs anything.
* The build time, the bytes (final and peak) are printed once per build.
