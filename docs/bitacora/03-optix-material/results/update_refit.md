`RS_OPTIX_UPDATE_BENCH=1`, package_552k (552,008 spheres, 519,767 cylinders), 3 runs (the three runs agree within 1 ms).
"built" is the first build of the process (it includes the lazy initialisation of OptiX: about 5 ms in "instances");
"rebuilt" is a second full build, now allowing updates; "refit" is the update in place with the same data.

| mode | built (cold) ms | structures MB | peak MB | rebuilt for updates ms | structures MB | refit ms |
|---|---|---|---|---|---|---|
| custom spheres, custom cylinders | 12.7-13.0 | 24.6 | 98 | 6.4-6.9 | 33.0 | 2.3-2.4 |
| native spheres, custom cylinders | 13.1-14.0 | 24.8 | 98 | 6.7-7.1 | 43.4 | 1.3-1.5 |
| custom spheres, curves | 13.4-14.7 | 25.5 | 100 | 7.7-7.9 | 52.1 | 1.9-2.0 |
| native spheres, curves | 13.1-13.7 | 25.7 | 100 | 7.4-8.2 | 62.5 | 1.1-1.2 |

Structures = what stays allocated after compaction (spheres GAS + cylinders GAS + IAS). Peak = most device memory taken
since the start of the build (cudaMemGetInfo, 2 MB granularity), including the scene's own build inputs and scratch.
