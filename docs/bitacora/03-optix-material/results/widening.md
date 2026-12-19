Experiment `widening_experiment.patch` (not part of the code): the boxes of the custom primitives are built with the
widened radius (rc::effectiveSphereRadius / effectiveCylinderRadius) for the camera of each pose.
Number of primitives whose widened radius is larger than the real one, counted in the box kernel on every rebuild
(13 rebuilds per run: the poses 0, 195, -1 and the frames in between):

| config | spheres widened | cylinders widened |
|---|---|---|
| package_552k | 0 in all 13 | 0 in all 13 |
| loaded_1aga | 0 in all 13 | 0 in all 13 |

Differing pixels (channel off by more than 8) between OptiX custom with the normal boxes and with the widened boxes:
0.000 % in the 18 cases (3 poses x 2 configs x {both, cylinders only, spheres only}); the PNGs are byte-identical in the
case that was compared by hash (package_552k, pose -1).
