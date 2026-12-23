# Molecular viewer

`molecular_viewer` holds every version of the rasterizer in one window and switches between them without losing the scene
or the camera. The separate programs still exist, unchanged: use them to measure.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix -Targets molecular_viewer
out/build/ninja-release/bin/molecular_viewer/molecular_viewer.exe
```

It finds the `assets/` folder by itself. Options: `--version hybrid|std|optix|ooc|fst|snd|seq` for the first version and
`--config <file>` for the scene. Without `-Optix`, or without CUDA, those versions are listed but cannot be chosen, and the
list says why.

## Controls

| Gesture | Effect |
|---|---|
| Drag | turn around the point that was touched |
| Drag with the right or middle button, or Shift + drag | move the view |
| Wheel | go towards the pointer or away |
| Click, double click | select an atom or bond, go to it |
| W A S D, Q E (Shift: faster) | fly; the image must have the focus |
| F, F8, Tab | see everything, save the view, hide the panels |

Panels can be moved, joined and closed; the layout is kept in `molecular_viewer.ini`, next to `assets/`. "Ver > Restaurar
disposición" brings the first one back. A molecule file can also be dropped on the window. Views go to
`media/checkpoints.csv`, the same file F8 writes in the separate programs.

## Code

| File | What it does |
|---|---|
| `versions` | The list of versions and how to create each one. A new version is one more entry here. |
| `session` | Scene, live version and image. The panels write what the user wants in `Session::wanted`, and `apply()` does it once at the start of a frame. If a version fails, the previous one comes back. Knows nothing of ImGui. |
| `navigator` | Camera gestures (orbit, pan, zoom, fly). Knows nothing of the mouse, so that a phone can use it later. |
| `interface` | Panels and mouse. |
| `app` | Window and loop. |
| `self_test` | The checks below. |

Only one version is alive at a time: the old one is destroyed before the new one is created. Its last image stays on
screen because `Session` keeps its own copy.

## Checks

```powershell
python tools/molecular_viewer/check.py package_552k out/check_552k
```

Needs the separate programs built. It compares every ordered pair of versions with the picture of the separate program,
changes the size 200 times per version (40 in the two slowest), and clicks 25 points of the image comparing the selected
atom with a search over every sphere. It also leaves pictures of the window. Exit code 0 means that everything passed.

## Limits

* Each version keeps its own background color and light, as in its separate program.
* The out-of-core version draws no bonds and does not play trajectories.
* The time shown by default is only the CPU side. "Medición exacta" waits for the GPU; for published numbers use
  `verification/`.
