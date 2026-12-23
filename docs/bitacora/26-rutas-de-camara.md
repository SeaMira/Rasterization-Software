# 26. Rutas de cámara, curva suave y capturas

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos** salvo donde se indica.
**Equipo:** RTX 5070 Ti (70 SM), controlador 610.88, Windows 10, 1024×1024. Escena `loaded_1aga` y una trayectoria
sintética de 20 000 átomos y 37 pasos (`02-cuda-graphs-material/make_trajectories.py`).

## Qué cambia

Es la fase 5 del perfilador ("navegación completa", entrada 07 de su bitácora). El perfilador da las poses; aquí solo se
pone la cámara donde dice (`include/render/profiling_navigation.h`). Todo esto existe solo con `RASTER_PROFILER=ON`: sin él la
cámara va en línea recta entre los puntos de control, con el mismo código de antes.

| Opción o tecla | Qué hace |
|---|---|
| `--curve catmull_rom` | Une los puntos con una curva suave que pasa por todos, a velocidad constante. Sin ella, rectas como siempre |
| `--route <path.json>` | Sigue una ruta del perfilador: cada punto puede llevar apertura y cuadro de la dinámica molecular |
| F8 | Además del CSV de siempre, añade la pose a `media/checkpoints.json` (una ruta para `--route`) |
| F9 | Graba cada cuadro mientras se navega, en `media/routes/route_<n>.json` |
| `--record-route <archivo>` | Guarda las poses de los cuadros medidos como ruta |
| `--capture color,depth,id` | Cada `--screenshot` guarda también profundidad (float32) e identificador (uint32) en `.npy` |

**Por qué una curva.** Con rectas la cámara cambia de dirección de golpe en cada punto. La curva centrípeta pasa por todos
los puntos sin formar lazos, y con velocidad constante cada cuadro avanza lo mismo; sirve para vuelos que se ven fluidos y
para repartir los cuadros de un barrido por igual a lo largo del camino.

**Por qué marcar las capturas.** Leer una imagen de la GPU obliga a esperar a que termine. Cada lectura (el BMP del color,
la profundidad, los identificadores) está dentro de `PF_CAPTURE()`, que marca su cuadro en la sesión. El lector del
perfilador falla si un cuadro **medido** tiene capturas, así que la regla "tiempo y capturas en ejecuciones separadas" se
comprueba en cada sesión.

**Cuadro de la dinámica molecular.** Si una ruta lo nombra, los átomos van a ese cuadro del archivo (si la escena se cargó
de un archivo con varios). La sesión guarda en cada cuadro cuál se mostró.

## Pruebas

* **Repetir una ruta da las mismas poses bit a bit.** Híbrido con `--curve catmull_rom` por los 240 puntos de `loaded_1aga`,
  120 cuadros, dos lanzamientos: diferencia 0 en todas las cifras de la pose y en el cuadro de la dinámica molecular. Con una
  ruta de 3 puntos que mueve los átomos (cuadros 0, 18 y 36): dos lanzamientos iguales, y snd recorre las mismas poses y
  cuadros que el híbrido. Lo mismo con la versión descargada desde GitHub.
* **La ejecución de tiempo no lee imágenes.** Ningún cuadro con capturas en las 5 ejecuciones de tiempo. En las de captura,
  en los 6 pipelines, 2 cuadros con capturas (las poses 0 y 2) y ninguno medido; profundidad e identificadores de
  1024 × 1024.
* **Las rectas no cambiaron.** Sin `--curve`, los 7 pipelines recorren poses idénticas a las de la fase 4.
* **Una grabación se repite.** `--record-route` y luego `--route` con `--frames 119`: posición idéntica, dirección con
  diferencias de hasta 8·10⁻⁷ (la cámara recalcula sus ángulos desde el punto de mira).
* **Velocidad constante.** 4 800 cuadros: 4 764 de 4 799 pasos a menos del 5 % de la mediana; los más cortos caen donde el
  recorrido de la escena se devuelve.
* **Un hallazgo.** Al cambiar de cuadro de la trayectoria, la copia de las posiciones nuevas a la GPU no estaba dentro de
  ninguna pasada (34 copias de CUDA sin pasada en 36 cuadros del híbrido). Pasaba también con `--toggle trajectory`. Ahora
  la marca "Trajectory frame" la contiene y `summary` sale limpio.
* Pruebas unitarias 16 de 16 con y sin perfilador. `verification/check_profiler_off.py`: 97 marcas en 20 archivos, sin rastro
  con el perfilador apagado. Sin perfilador, `--curve catmull_rom`, `--route` y `--record-route` se rechazan con un mensaje.
* Out-of-core cubre menos píxeles en las capturas (8 % frente a 14 % en la pose 0) porque no dibuja enlaces, como ya dice su
  panel; no es un efecto de esta entrada.

## Límites

* Volver a recorrer una grabación repite la posición exacta, pero no la dirección bit a bit (ver arriba).
* En el vuelo interactivo (tecla P) la curva avanza un tramo por segundo, como antes; la velocidad constante es para
  `--frames`.
* Para comparar pipelines conviene no mover los átomos: en la escena de prueba, "Trajectory frame" toma 3,6 ms de CPU por
  cuadro (leer el archivo de texto de 20 000 átomos) y 0,02 ms de GPU (la copia), de un cuadro de 4,0 ms.

## Cómo repetirlo

```bash
cmake --preset ninja-release -DRASTER_PROFILER=ON && cmake --build out/build/ninja-release
cd out/build/ninja-release
RS_PROFILE=out1 ./bin/cuda_hybrid_binning/cuda_hybrid_binning_pipeline.exe --config <scene.json> --curve catmull_rom --frames 120
RS_PROFILE=out2 ./bin/cuda_hybrid_binning/cuda_hybrid_binning_pipeline.exe --config <scene.json> --curve catmull_rom --frames 120
python -m rastersoft_profiler poses out1 out2                  # "same poses"
./bin/snd_parallel/gpu_cull/snd_gpu_cylinders.exe --config <scene.json> --screenshot shot.bmp --poses 0,2 --capture color,depth,id
```
