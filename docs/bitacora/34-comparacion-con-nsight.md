# 34. Comparación con Nsight y nombres antiguos de las pasadas

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos** salvo donde se indica.
**Equipo:** RTX 5070 Ti (70 SM), controlador 610.88, Windows 10, Nsight Graphics 2026.2.0. Pose quieta (`--hold 60`), escenas
`package_552k` y `loaded_1aga`. Las capturas son del código anterior a los PR #42 a #48.

## Qué se buscaba

Es la fase 6 del perfilador ("validación externa"). Dos cosas: comprobar nuestros tiempos con una herramienta ajena, y poder
leer los resultados de la tesis, tomados con Nsight, junto a los de hoy, aunque las pasadas hayan cambiado de nombre.

## Comparación, en corto

El detalle está en la entrada 08 de la bitácora de `rastersoft-profiler`.

* **OpenGL coincide**: fst, snd y std tienen el mismo orden de pasadas y ninguna difiere en 5 puntos del cuadro o más. En
  `package_552k`, `Sphere Shader` de fst mide 7,515 ms con nuestro perfilador y 7,504 con Nsight.
* **CUDA coincide solo donde Nsight mide bien.** Nsight mide el primer cuadro de cada captura e inventa los demás, y cuenta los
  huecos entre kernels como parte de la pasada. Con esa misma definición, el híbrido sin CUDA graph calza (`Cylinder: Small Raster`,
  0,121 y 0,123 ms). Con graph, Nsight le asigna el dibujo a `Resolve`.
* **Un dato útil**: en la escena de 126 átomos, `Cylinder: Sort+RLE` trabaja 0,0085 ms y ocupa 0,173. Son muchos kernels muy
  cortos con esperas entre ellos; el tiempo no está en ordenar.

## Dos fallos que aparecieron

1. **El híbrido sin graph no grababa tres pasadas.** `Sort+RLE`, `Tiled Raster` y `Small Raster` tenían marca para NVIDIA pero no
   para nuestro perfilador, y su tiempo quedaba suelto en `Hybrid Binning Frame`. Las marcas no pueden ir en
   `binning_pipeline.cu`: usa la biblioteca CUB, nvcc nunca lo compila dos veces igual, y `check_profiler_off.py` no podría
   demostrar que apagadas no dejan rastro. Por eso la marca (`NvtxRange`) se define en el `.cpp` y el `.cu` solo la usa.
2. **std no tenía etiquetas para Nsight.** Las perdió al reescribir el renderer. Volvieron con `DebugGroup`.

La imagen, la profundidad y los identificadores son iguales bit a bit antes y después (híbrido con y sin graph en `package_552k`,
std en las dos escenas). El tiempo de CPU de `Render` en std, en `loaded_1aga`, es de 66 a 67 µs con y sin etiquetas.

## Nombres antiguos

`benchmark/nsight_analysis/pass_names.json` da el nombre de hoy de cada pasada de `benchmark/nsight_gr_results`. Varias antiguas pueden
ir a una de hoy: hay que **sumarlas**. `null` significa que hoy no existe:

| Versión | Antigua | Hoy | Por qué |
|---|---|---|---|
| std | `Sphere Culling Shader`, `Cylinder Culling Shader` | `Sphere Culling`, `Cylinder Culling` | solo el nombre |
| híbrido | `Screen Clear` | `Clear` | solo el nombre |
| híbrido | `Sphere: Classify` + `Cylinder: Classify` | `Classify` | los dos tipos se clasifican juntos |
| híbrido | `…: Sort+RLE+TileOffsets` | `…: Sort+RLE` | sin la tabla de inicio por tile |
| híbrido | `…: Expand WorkGroups` + `…: Tiled Raster WG` | `…: Tiled Raster` | una sola pasada |
| híbrido | `Sphere Pipeline Binning`, `Cylinder Pipeline Binning` | `null` | contenían las pasadas de cada tipo |
| híbrido, ooc | `cub::…` | `null` | son marcas de la biblioteca, dentro de otra pasada: sumarlas contaría dos veces |
| ooc | `Thrust Sort (Depth)` | `Depth Sort` | ya no usa Thrust |
| ooc | `Request Generation`, `Build Active Atom List` | `null` | eliminadas al dibujar directo desde la reserva de bloques |
| ooc | `Screen Clear` | `null` | existe, pero sin marca propia: está en `OOC Frame` |

Un nombre igual no significa el mismo trabajo. Antes, dibujar incluía dar color; hoy el color se calcula en `Resolve` o
`Resolve Shader`, que no tienen nombre antiguo. Con CUDA graph (lo normal hoy) las pasadas del híbrido y de ooc no se ven por
separado: para comparar con la tesis hay que grabar con `--toggle cuda_graph`.

`python verification/check_pass_names.py` comprueba que cada nombre de los resultados está en la tabla y que cada nombre de hoy
sigue en el código. No usa la GPU y tarda unos 12 segundos.

## Repetir la medición

Como administrador: `34-material/nsight.ps1` (unos 11 minutos). Después, por caso:

```bash
python -m rastersoft_profiler nsight out/nsight/<caso>/solo-1/session --exports out/nsight/<caso>/nsight-1
```
