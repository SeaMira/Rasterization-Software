# 16. Tiempo de GPU por pasada y poses guardadas

**Fecha:** 19 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos** salvo donde se indica.
**Equipo:** RTX 5070 Ti, Windows 10, 1024×1024, sin vsync.

## El problema

La entrada 15 dejó marcas en los pipelines, pero solo guardaban tiempo de CPU. Comparar técnicas con el tiempo del cuadro
completo mezcla el dibujo con todo lo demás: la interfaz, la copia a la ventana y la espera de Windows. Además, las poses
interesantes que uno encuentra navegando no se podían guardar.

## Qué cambia

* Con el perfilador conectado se graba el tiempo de GPU de cada pasada de OpenGL y de cada kernel de CUDA, con la pose de
  cada cuadro. El método, sus pruebas y sus errores están en la entrada 03 de la bitácora de `rastersoft-profiler`.
* Marcas nuevas: borrado de la versión estándar e interfaz.
* **F8** (o un botón) guarda la pose actual en `media/checkpoints.csv`, en cualquier pipeline y sin perfilador.
  `--checkpoints <archivo>` la usa como recorrido. Los números se escriben con 9 cifras, que devuelven el mismo valor exacto.
* Apagado sigue sin dejar rastro: 47 marcas, archivos objeto iguales byte a byte a los de una copia sin marcas.

## Qué se aprendió

### En una molécula pequeña casi no se mide el dibujo

`1AGA` (126 átomos y 142 enlaces), cámara fija. Mediana de 6 a 8 lanzamientos, en microsegundos:

| Pipeline | Cuadro completo (grabando) | Dibujo en la GPU | Copia a la ventana en la GPU |
|---|---|---|---|
| std | 337 (de 243 a 348) | 23,6 | 91 (de 58 a 97) |
| snd | 239 (de 219 a 297) | 52,2 | 52 |
| Híbrido | 636 (426 sin grabar) | 76,9 | 182 |
| Out-of-core | 1139 | 762 | 52 |
| fst | 2183 | 2025 | 50 |

En std el dibujo es entre un 7 y un 10 % del cuadro. **Comparar std, snd y el híbrido por fps en moléculas pequeñas compara sobre todo
la ventana y la interfaz**, no las técnicas. Conviene informar el tiempo de GPU del dibujo junto a los fps.

### Las dos velocidades de snd y std

Estaba pendiente por qué el mismo programa corre unas veces a 0,24 ms y otras a 0,34. En 8 lanzamientos de std:

| | Lanzamientos rápidos (3) | Lentos (5) |
|---|---|---|
| Dibujo en la GPU | 23,6 µs | 23,6 µs |
| Copia a la ventana en la GPU | 58–59 µs | 90–97 µs |
| Interfaz en la CPU | 23 µs | 53–55 µs |
| Cambio de imagen (`Swap`) en la CPU | 110–112 µs | 139–141 µs |

El dibujo no cambia nada. Toda la diferencia está en presentar la imagen. No se sabe qué la decide en cada lanzamiento; es
probable que sea cómo Windows combina la ventana con el escritorio, pero no se comprobó. El tiempo de GPU por pasada queda
libre de este problema: en std y snd varía menos de un 1 % entre lanzamientos.

### En una escena grande sí domina el dibujo

`package_552k` (552.008 átomos), 200 cuadros de todo el recorrido, mediana grabando:

| | Cuadro | GPU | Kernels que más cuestan por cuadro, de media |
|---|---|---|---|
| Híbrido | 2,05 ms | 1,72 ms | átomos pequeños 0,66; enlaces pequeños 0,42; átomos por tiles 0,38; enlaces por tiles 0,14; clasificar 0,11; ordenar (Onesweep) 0,05 |
| Out-of-core | 2,27 ms | 1,79 ms | dibujar bloques 39,7; todo lo demás junto, unos 0,2 |

En el out-of-core la media de `blockRasterKernel` (39,7 ms) es muy superior a su mediana (0,61 ms): unos pocos cuadros con la
cámara muy cerca de los átomos llegan a 200 ms. Dibujar esos átomos cercanos por tiles, como hace el híbrido, es el tema de
la entrada 17.

## Pruebas

* Pruebas unitarias 13 de 13, con el perfilador apagado y encendido. La nueva cubre el archivo de poses.
* F8 probado con pulsaciones reales en una ventana: dos pulsaciones, dos poses.
* Siete pipelines grabados dos veces: las poses son idénticas bit a bit, también entre pipelines. En los seis principales
  ningún kernel queda sin pasada.
* Matriz de `verification/`: todas las imágenes iguales a la referencia, salvo las del out-of-core con expulsión, ya
  conocidas. Los avisos de tiempo que quedan (out-of-core +16 %, versión de CPU +13 %) salen igual al ejecutar `main` sin estos cambios:
  2,19 frente a 2,18–2,25 ms, y 5,4 frente a 5,8 ms. La referencia guardada es antigua y falta renovarla.

## Límites

* Grabar CUDA alarga el cuadro del híbrido en 0,21 ms: el tiempo del cuadro se toma sin grabar.
* El trazado de rayos de OptiX no se ve (CUPTI no lo informa).
* En los pipelines con CUDA, la copia a la ventana incluye el cambio de CUDA a OpenGL. No se separó.
* Una sola GPU y un solo controlador.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Profiler
cd out/build/ninja-release
$env:RS_PROFILE = "D:/sesion-1"
./bin/standard/gpu_cull/std_gpu_cull.exe --config ../../../verification/configs/loaded_1aga.json --frames 240 --warmup 60 --hold 120
python -m rastersoft_profiler summary D:/sesion-1
```
