# 27. ImGui 1.93.1 con paneles acoplables

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos**.
**Equipo:** RTX 5070 Ti, controlador 610.88, Windows 10, 1024×1024.

## El problema

El visor nuevo (entrada 28) necesita paneles que se puedan mover y juntar, como en VTX. La versión de ImGui del proyecto
(1.91.9, sin publicar) no los tiene: están en otra rama, la *docking*. ImGui lo comparten todos los programas, así que
cambiarlo puede afectarlos a todos. Por eso va en un cambio aparte, con su propia comprobación.

## Qué cambia

* `extern/imgui` pasa a la etiqueta `v1.93.1-docking`. Es una versión publicada, no un punto intermedio.
* `FontGlobalScale` quedó obsoleto en la 1.92: ahora es `style.FontScaleMain`, con el mismo valor (1,5).
* Se quita de la compilación el archivo `imgui_impl_sdlrenderer3`. Pide un SDL más nuevo que el nuestro y no compila, y ningún
  programa lo usaba: todos dibujan con OpenGL.

Los paneles acoplables quedan apagados en los siete programas: hay que activarlos a propósito.

## Cómo se comprobó

Se compilaron los siete programas dos veces, con el ImGui viejo y con el nuevo, y se corrió la verificación completa (20
casos) dos veces por lado, alternando. La referencia guardada en el repo era antigua para out-of-core, así que se hizo una
nueva con las dos pasadas del ImGui viejo.

* **Imágenes:** iguales en los 20 casos. La mayor diferencia es 0,002 % de los píxeles, en std (límite: 0,5 %).
* **Tiempos:** 19 de 20 casos dentro de la tolerancia. `loaded_1aga/snd` salió 0,057 ms más lento (+24,7 %, con una tolerancia
  de 23,1 %).

Ese caso se repitió 8 veces por lado, alternando:

| Mediana por pasada (ms) | ImGui viejo | ImGui nuevo |
|---|---|---|
| snd, mediana de 8 | 0,212 (0,204 a 0,248) | 0,225 (0,210 a 0,292) |
| fst, mediana de 8 | 4,351 (4,306 a 4,410) | 4,352 (4,296 a 4,399) |

Los rangos de snd se cruzan y la diferencia, 0,013 ms, es menor que los 0,05 ms que el proyecto considera una regresión. Es
el programa de las "dos velocidades" de la entrada 16. **No se puede descartar que la interfaz nueva cueste cerca de una
centésima de milisegundo**; en escenas grandes no se nota (package_552k: −0,0 %).

La tabla completa está en [comparacion.md](27-material/comparacion.md).

## Un error en el camino

La primera comparación no servía: la compilación había fallado (por el archivo de arriba), quedaron los programas viejos en la
carpeta, y la verificación comparó el ImGui viejo consigo mismo. Todo salía bien. Se descubrió al compilar el visor. Lección:
mirar `build_status.json` antes de medir, no el código de salida de una cadena de órdenes.

## Límites

* La verificación toma las imágenes sin la interfaz, así que no comprueba cómo se ven los paneles de los programas.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix
powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_all.ps1 -OutDir out/nuevo
python verification/compare.py --make-baseline out/viejo1 out/viejo2 --baseline out/referencia
python verification/compare.py out/nuevo --baseline out/referencia
```
