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

## From the phone

"Teléfono > Usar desde el teléfono…" shows a QR code. The phone needs a browser and [Tailscale](https://tailscale.com),
with the same account as the computer; nothing else is installed. The page shows the image, moves the same camera and
changes the same options.

| Gesture | Effect |
|---|---|
| One finger | turn around the point that was touched |
| Two fingers | move and zoom |
| Tap, double tap | select an atom or bond, go to it. In an empty place: see everything |

While something moves the phone gets a video (H.264, up to 60 images per second and the complete resolution); when it stops, a
complete JPEG. Bits and size of the video follow the network. If the video cannot connect or be shown, small JPEG images take its place
by themselves; "Opciones > Datos" says which of the two is used. The
image has the shape of the phone while it has the control. Using the mouse on the image takes the control back, and the phone
has a button to ask for it.

From a console: `--phone` turns it on and writes the link; `--phone-minutes <n>` makes the link last longer than two minutes,
`--phone-port <n>` changes the local port (8765), `--phone-only-here` leaves Tailscale out, to try the page on the same computer, and
`--phone-no-video` uses only JPEG images. `--minimized` starts without covering the screen: the phone gets its image all the same.

**Who may enter.** It is off until someone turns it on, and the status bar says so while it is on. The server listens only to `127.0.0.1`;
`tailscale serve` brings the phone to it with HTTPS, on port 8443, only from the devices of the user's own network. The entry is
removed when it is turned off. `Host` and `Origin` must be exactly the ones of the page. The key of the link works once; the phone
keeps another one to come back after a cut, until the viewer closes or "Desconectar y olvidar" is pressed. One phone at a time.
The video goes directly by UDP, encrypted, and listens only on the Tailscale address of this computer. How to connect travels through
the page's own connection, so only who entered can get it; no server of others is used. The addresses that the browser sends are thrown away: this
computer answers, and never calls where a message says. Only gestures are heard by that way.

**What it may ask.** The options marked `Option::remote`, with a value that they accept; the commands `fit`, `back`, `undo`, `redo`, `play`,
`deselect` and `dismiss`; and the scenes that the "Escena" panel lists, by their number. Never a path. The options that open scenes, reserve
memory or write to the disk are only on the computer. Messages have at most 64 KB; 120 gestures and 5 orders per second.

**Messages.** JSON texts through a WebSocket, except the images. The first one is `hello` (`protocol`, `key` or `device`) and the answer `welcome`.

| From the phone | |
|---|---|
| `viewport`, `visible`, `control` | size in pixels; if someone looks at the page; ask for the control |
| `gesture` | `n` (one for each time a finger comes or goes), `kind`, start, and all that was moved **since the start**, so a lost message does not matter |
| `tap`, `set`, `command`, `open` | place; option and value; one of the list; number of the scene |
| `seen` | bytes received, with which the computer measures the network |
| `video`, `answer` | if the page can show a video; what the browser answers to `offer` (SDP) |
| `watch` | packets of the video that came and that were lost, and images shown, twice each second |

| From the computer | |
|---|---|
| `options`, `values` | the declaration of the options, and the values that changed |
| `scenes`, `status`, `times`, `busy` | list to open; version, selection, control and errors; frames per second; a text while something takes long |
| `ok`, `err` | answer to an order |
| `offer` | how to connect the video (SDP) |
| images | parts of at most 32 KB. Seven little-endian integers go first: number, first byte, total bytes, last gesture it shows, size, 1 if it is the complete one, and when it was drawn |

The video has a channel that may lose messages: `gesture` comes by it, except the last one of each movement, and `frame` goes, with the last
gesture that each image shows. Images and video use the same clock (1/90000 s), so the page never shows an old one over a new one.

`ping` and `pong` go both ways. The closing codes are 4001 (bad key), 4002 (another phone came) and 4003 (turned off).

## While something is measured

If the folder that `verification/run_one.ps1` uses as a lock exists, the viewer stops drawing, says so, and goes on when it is gone.
`--ignore-measurements` turns this off.

## Code

| File | What it does |
|---|---|
| `versions` | The list of versions and how to create each one. A new version is one more entry here. |
| `session` | Scene, live version and image. `Session::wanted` holds what the user asks for, and `apply()` does it once at the start of a frame. If a version fails, the previous one comes back. Knows nothing of ImGui. |
| `control` | The options of the viewer, the queue of orders, undo and the files. Any thread may leave an order; they are done at the start of a frame. |
| `navigator` | Camera gestures (orbit, pan, zoom, fly). The mouse and the phone make the same calls. |
| `interface` | Panels and mouse. |
| `app` | Window and loop. |
| `phone/` | `phone`: what the phone asks and gets. `server`: web page, WebSocket, keys and limits. `images`: from the card to JPEG without stopping the drawing. `video`: from the card to H.264 with NVENC, without passing through the memory of the computer. `call`: WebRTC. `rate`: how many bits. `tailscale`: publishing. `message`: the JSON. `page.*`: the page, which goes inside the program. |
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

```powershell
python tools/molecular_viewer/check_phone.py package_552k out/phone_552k
```

Talks to the server as an intruder would, and then uses the real page in Chrome with simulated fingers, through a network that it cuts and
slows down, for the page and for the video. Then it repeats it without video. It needs Pillow and numpy, and does not use Tailscale.

## Limits

* Each version keeps its own background color and light, as in its separate program.
* The out-of-core version draws no bonds and does not play trajectories.
* The time shown by default is only the CPU side. "Medición exacta" waits for the GPU; for published numbers use
  `verification/`.
