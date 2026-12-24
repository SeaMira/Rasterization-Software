# Molecular viewer

`molecular_viewer` holds every version of the rasterizer in one window and switches between them without losing the scene
or the camera. The separate programs still exist, unchanged: use them to measure.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix -Targets molecular_viewer
out/build/ninja-release/bin/molecular_viewer/molecular_viewer.exe
```

It finds the `assets/` folder by itself. Options: `--version hybrid|std|optix|ooc|fst|snd|seq` for the first version and
`--config <file>` for the scene and the options, and `--set section.option=value`, as many times as needed. Without `-Optix`, or without CUDA, those versions are listed but cannot be chosen, and the
list says why.

## Controls

| Gesture | Effect |
|---|---|
| Drag | turn around the point that was touched |
| Drag with the right or middle button, or Shift + drag | move the view |
| Wheel | go towards the pointer or away |
| Click, double click | select an atom or bond, go to it |
| W A S D, Q E (Shift: faster) | fly; the image must have the focus |
| F, Backspace | see everything, return to the view before the last jump |
| F8, Tab | save the view, hide the panels |
| Ctrl + Z, Ctrl + Y | undo or redo a change of options; it never moves the camera |
| Ctrl + click on a bar | write the number |

Panels can be moved, joined and closed; the layout is kept in `molecular_viewer.ini`, next to `assets/`. "Ver > Restaurar
disposición" brings the first one back. A molecule file can also be dropped on the window. Views go to
`media/checkpoints.csv`, the same file F8 writes in the separate programs.

## Options

Every option has a name, `section.option`, and the panel, `--set`, the files and undo all use the same declaration of it.
Right click on an option shows its name and returns it to its first value. "Propiedades" has a search box that also finds the
options of the versions that are not running; their values wait until the version starts.

```powershell
molecular_viewer.exe --version ooc --set outofcore.occlusion_method=hiz --set view.outlines=true
```

* Options that may take long (another scene, other blocks on the disk) wait for "Aplicar", so that several go together.
* A value that the option cannot take is rejected and the reason is shown.
* "Archivo > Guardar ajustes" writes scene, version, options and camera as JSON. The sections and names are the ones of
  `assets/config/README.md`, so the separate programs read it with `--config`; they skip what they do not know.
  Opening a file returns what it does not say to its first value, except the camera and the window.
* `--toggle` of the separate programs keeps its names, and now also takes `name=value` for every option of a version.

A version declares its options in `Renderer::params()` (`include/render/param.h`): name, text, range or choices, and how to read
and change it. Nothing else has to be written for a new one.

## Code

| File | What it does |
|---|---|
| `versions` | The list of versions and how to create each one. A new version is one more entry here. |
| `session` | Scene, live version and image. `Session::wanted` holds what the user asks for, and `apply()` does it once at the start of a frame. If a version fails, the previous one comes back. Knows nothing of ImGui. |
| `control` | The options of the viewer, the queue of orders, undo and the files. Any thread may leave an order; they are done at the start of a frame. |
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
atom with a search over every sphere. Then it changes every option of each version by text, undoes it, and checks that a file with
the changes gives the same values and the same picture as the orders did. It also leaves pictures of the window. Exit code 0 means that everything passed.

## Limits

* Each version keeps its own background color and light, as in its separate program.
* The out-of-core version draws no bonds and does not play trajectories.
* The time shown by default is only the CPU side. "Medición exacta" waits for the GPU; for published numbers use
  `verification/`.
