# scene_config.json

Missing keys take the defaults declared in `include/utils/scene_config_loader.h`.

## scene

| Key | Values | Default |
|---|---|---|
| `type` | `LOADED_SCENE`, `GRID_SCENE`, `PACKAGE_SCENE` | `LOADED_SCENE` |
| `file` | molecule file under `assets/molecules` | `1AGA.mmtf` |
| `sphere_count`, `cylinder_count` | maximum atoms and bonds | `552008`, `519767` |
| `frame_mode` | `merge_all`, `first`, or a zero-based frame index | `merge_all` |

An unknown `type` or `frame_mode` stops the program with an error.

### frame_mode

Only affects `LOADED_SCENE`.

- `merge_all` loads every frame of the file into one scene, so the models of a multi-model
  file are **superimposed** (atoms with the same position and radius are stored once).
  It is the default because the thesis benchmarks were measured this way.
- `first` loads only the first frame. This is the correct choice for visualization.
- A number loads that frame only; it is an error if the file does not have it.
