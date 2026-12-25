# scene_config.json

Missing keys take the defaults declared in `include/utils/scene_config_loader.h`.

## scene

| Key | Values | Default |
|---|---|---|
| `type` | `LOADED_SCENE`, `GRID_SCENE`, `PACKAGE_SCENE`, `ASSEMBLY_SCENE` | `LOADED_SCENE` |
| `file` | molecule file under `assets/molecules` | `1AGA.mmtf` |
| `sphere_count`, `cylinder_count` | maximum atoms and bonds | `552008`, `519767` |
| `copies_x`, `copies_y`, `copies_z` | place the scene as a lattice of that many copies | `1` |
| `frame_mode` | `merge_all`, `first`, or a zero-based frame index | `merge_all` |

An unknown `type` or `frame_mode` stops the program with an error.

### frame_mode

Only affects `LOADED_SCENE`.

- `merge_all` loads every frame of the file into one scene, so the models of a multi-model
  file are **superimposed** (atoms with the same position and radius are stored once).
  It is the default because the thesis benchmarks were measured this way.
- `first` loads only the first frame. This is the correct choice for visualization.
- A number loads that frame only; it is an error if the file does not have it.

### Assemblies

`ASSEMBLY_SCENE` reads a text file with molecules and where each one goes:

```
# comment
molecule 4V6X.cif.gz
place 0 100.0 0.0 0.0
place 0 700.0 0.0 0.0  0.7071 0 0.7071 0
```

`molecule` loads a file of the same folder; they are numbered from 0. `place` puts the center of a
molecule at `x y z`, turned by the optional quaternion `w x y z`. Every placed atom is an atom of its
own. The out-of-core pipeline draws up to 2^32 - 2 of them without having them all in RAM; the others
expand the scene in memory and stop above 100 million.

## outofcore (disk)

`atoms_per_part` only affects scenes with placements.

| Key | Values | Default |
|---|---|---|
| `io_threads` | blocks read from the disk at the same time, 1 to 64 | `32` |
| `data_dir` | where the block file goes: `auto` (the fastest disk with room, or the one chosen in the "Disk" list of the interface), a disk (`S:`) or a folder. It takes about 21 bytes per atom while the scene is prepared and 8 afterwards | `auto` |
| `compact_blocks` | blocks of 4 KB, with positions rounded to 1/4096 (0.00012 Å off at most). `false`: every float as it is, 21 bytes per atom. Another value prepares the scene again | `true` |
| `read_together` | neighbouring blocks that one read of the disk may bring, 1 to 32 | `8` |
| `max_visible_blocks` | blocks in view the lists have room for at first; they grow when a frame sees more. `0`: the whole scene | `262144` |
| `max_requests_per_frame` | blocks sent to the GPU per frame at most | `1024` |
| `compact_pool` | atoms of 8 bytes in the GPU instead of 21, so 2.6 times the blocks fit (raise `max_block_pool_slots`); 4 bytes more of pinned RAM each. Needs `compact_blocks` | `false` |
| `proxies` | what a far group of atoms, or a block on its way, is drawn as: `ellipsoids` or `spheres` (one per block) | `ellipsoids` |
| `ellipsoids_per_block` | `1`, `2`, `4` or `8`; each takes 16 bytes of GPU memory | `8` |
| `lod_area` | a group that covers less than this part of the screen is drawn that way; `0`: none | `0.005` |
| `atoms_per_part` | atoms prepared at once; more is more RAM | `33554432` |

## view (optional)

Initial state of the viewer controls. A config without this section draws exactly what it
always did. Everything can also be switched at run time, with the checkboxes of the "View"
panel or their keys:

| Key | Technique |
|---|---|
| F1 / F2 | spheres / cylinders |
| F3 | cylinder caps |
| F4 / F5 | ambient occlusion / its smoothing |
| F6 | outlines |
| F7 | occlusion culling (`render.with_occlusion_culling`; `outofcore.occlusion_method` in the out-of-core version; not available in hybrid binning) |

A technique that is off runs no pass at all. Switching occlusion culling rebuilds the
pipeline, which takes a moment in large scenes.

| Key | Values | Default |
|---|---|---|
| `color_mode` | `uniform` (the pipeline's own colors), `cpk` (Jmol colors by element) | `uniform` |
| `representation` | `default` (as loaded), `ball_and_stick`, `space_filling` (van der Waals radii, no bonds), `licorice` (atoms as wide as bonds) | `default` |
| `cylinder_caps` | close the open ends of bonds | `false` |
| `ambient_occlusion` | screen-space ambient occlusion post effect | `false` |
| `ambient_occlusion_blur` | smooth the ambient occlusion; has no effect while it is off | `true` |
| `outlines` | silhouette/edge outlines post effect | `false` |
| `trajectory_fps` | playback speed of multi-frame files | `10` |

An unknown `color_mode` or `representation` stops the program with an error.

Post effects cost one extra compute pass and make the pipeline write its depth and entity id
targets; they are off by default so benchmarks are unaffected.

### Viewer interaction

- **Right mouse button (held)** + mouse/WASD: camera, as before.
- **Left click** on the image (outside the control panel): picks the atom or bond under the
  cursor and shows it in the "Selection" section; clicking on empty space clears it. The
  selection is highlighted when outlines are on.
- **Trajectories**: with `frame_mode` set to `first` or a frame index on a multi-frame
  `LOADED_SCENE` file, the "Trajectory" section plays the frames in order (atom count and
  order must match the loaded frame). `merge_all` has no playback because it superimposes
  all the frames.
