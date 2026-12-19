# 11. Out-of-core: oclusión sin errores, dibujo directo del pool y precarga

Fecha: 2026-12-19. Todos los números son **medidos**, 1024×1024, solo esferas. Escenas: la cápside del VIH (3J3Q,
2,44 millones de átomos, 4.768 bloques) y la rejilla `package_552k` (552.008 átomos, 1.079 bloques). El estudio previo, con
la literatura y los prototipos, está en `reports/Oclusión streaming y binning en GPU.md` (copia local, no está en el repositorio).

## Resumen

| Cambio | Por qué | Efecto |
|---|---|---|
| Hi-Z mira todas las casillas | miraba 5 y borraba átomos visibles | de 3.884 píxeles mal a 1–2 |
| Hi-Z en dos fases, por defecto | con la cámara en movimiento faltaban átomos | de 191.452 píxeles mal a 1 |
| El raster lee el pool | se copiaban millones de átomos por cuadro | 49 MB menos de buffers en el VIH |
| CUDA Graphs por defecto | la CPU esperaba a la GPU cada cuadro | 16 % menos de tiempo en el VIH |
| Prioridades y precarga | los bloques llegaban tarde | cuadros con huecos: de 40 % a 0 % |

Cada técnica se puede cambiar con el programa abierto, y apagada no gasta nada.

## 1. Oclusión: un error que ya existía

**Qué es el Hi-Z.** Una versión pequeña de la imagen de profundidad. Cada casilla (16×16 píxeles) guarda el punto más
lejano de su zona. Un bloque está tapado si queda detrás de ese valor en *todas* las casillas que toca.

**El problema.** El programa miraba solo 5 casillas: el centro y las 4 esquinas. Si el hueco por donde se veía el bloque
caía en otra casilla, el bloque se borraba aunque fuera visible.

**El arreglo.** Se miran todas, con un píxel de margen. También se corrigió el paso de píxeles a casillas cuando el tamaño
de la ventana no es múltiplo de 16.

Píxeles distintos de los de «sin oclusión» con la cámara quieta, VIH, suma de 6 puntos:

| Versión | píxeles mal | de ellos, huecos |
|---|---|---|
| antes (5 casillas) | 3.884 | 1.000 |
| `hiz`, todas las casillas | 1–2 | 0 |
| `hiz_probabilistic` | 35 | 34 |

La prueba probabilística estima qué se ve a partir de la densidad. Además de equivocarse, obliga a ordenar los bloques por
profundidad. Era la opción por defecto y ahora es opcional.

## 2. Cámara en movimiento: dos fases

**El problema.** El Hi-Z se calcula con el cuadro anterior. Si la cámara se mueve, algo que estaba tapado se destapa, pero
la prueba todavía lo da por tapado. El átomo aparece un cuadro tarde.

**Se midió antes de decidir.** El plan decía: implementar dos fases solo si hay errores. Para verlos hizo falta una opción
nueva, `--pose-step`, que llega a cada punto en movimiento. Píxeles mal, suma de los puntos:

| Método | VIH lento (0,007) | VIH medio (0,083) | VIH rápido (0,5) | rejilla rápido (0,5) |
|---|---|---|---|---|
| `hiz` | 79 | 9.246 | 191.452 | 114.910 |
| `hiz_two_phase` | 1 | 1 | 1 | 0 |

La velocidad está en puntos del recorrido por cuadro. A la velocidad más alta, `hiz` llega a fallar en un 10 % de una imagen.

**Cómo funciona.** Primera fase: se prueba contra la profundidad del cuadro anterior y se dibuja lo que pasa; los bloques
rechazados se guardan en una lista. Segunda fase: se calcula el Hi-Z con lo que ya se dibujó en *este* cuadro y se vuelve a
probar a los rechazados. Los que ahora se ven se dibujan.

**Por qué es exacto.** Un bloque solo se queda fuera si está tapado por cosas que se dibujaron en este mismo cuadro.

**Cuánto cuesta.** Alrededor de 0,07 ms en el VIH, 7 % (con graphs, 1,036 → 1,106 ms). En la rejilla cuesta más, 0,54 ms
(1,992 → 2,533), porque el recorrido da saltos enormes y hay que recuperar muchos bloques. Se eligió por defecto porque la
diferencia es pequeña y la imagen es correcta. Quien prefiera velocidad puede usar `hiz`.

## 3. Dibujar directamente del pool

**Antes**: en cada cuadro un kernel copiaba todos los átomos visibles a una «lista de dibujo» y el raster leía la lista.
**Ahora**: cada grupo de hilos toma un bloque de la lista de bloques y lee sus átomos donde ya están.

| | antes | ahora |
|---|---|---|
| buffers del pipeline, VIH | 59,7 MB | 10,9 MB |
| buffers del pipeline, rejilla | 11,27 MB | 0,23 MB |
| tiempo en el VIH (`hiz`, sin graphs) | 1,306 ms | 1,237 ms |
| tiempo en la rejilla | 2,110 ms | 2,148 ms |

La ganancia principal es de memoria: la lista crecía con la escena. En tiempo gana un 5 % en el VIH; la diferencia en la
rejilla es ruido.

**El riesgo y cómo se comprobó.** Si el resolve lee el pool, nadie puede cambiar un hueco del pool hasta que termine. La
señal que espera la subida de bloques pasó a ir después del resolve. Para comprobarlo se hizo una versión temporal que
pinta de magenta un píxel cuando el rayo pasa claramente fuera del átomo que dice el pool, y se forzó la reutilización con
pools de 256 y 1.024 huecos:

| Caso | píxeles magenta | de |
|---|---|---|
| control: pool completo, no se reutiliza ningún hueco | 139 | 18,6 millones |
| pools pequeños, con graphs | 125 | 23,4 millones |
| pools pequeños, sin graphs | 162 | 23,8 millones |
| quitando la espera a propósito | 165 | 23,8 millones |

Con reutilización no hay más marcas que sin ella, así que no aparecen átomos equivocados. Las del control están siempre en
los mismos puntos del recorrido y no se investigó su origen. **Límite**: al quitar la espera tampoco apareció el error. El LRU ya evita tocar los huecos usados hace
poco, así que la espera es un segundo seguro que esta prueba no llega a ejercitar; se mantiene porque el orden sin ella no
está garantizado.

*Un paso en falso*: la primera versión de la prueba comparaba el punto de impacto exacto y marcó entre 14 y 893 píxeles por
imagen. Parecía un error grave, pero el control daba la misma proporción: eran los bordes de las esferas, donde un redondeo
decide si el rayo toca o no. Sin el control se habría «arreglado» algo que no estaba roto.

## 4. Streaming: qué bloque leer primero

Tres mejoras, medidas con el VIH y un tramo lento del recorrido:

* **Prioridades**: primero los bloques que más pantalla ocupan.
* **Precarga**: la CPU adivina dónde estará la cámara en 12 cuadros, sigue su movimiento en línea recta y pide esos bloques
  antes de que hagan falta.
* **Carga inicial** (opcional): llenar el pool antes de empezar. El VIH completo tarda 40 ms.

| Pool de 8.192 (cabe todo) | sin nada | + prioridades | + precarga |
|---|---|---|---|
| tramo 70–74: cuadros con huecos / bloques que faltan | 40 % / 5,8 | 46 % / 6,9 | **0 % / 0,0** |
| tramo 70–110 (10 veces más rápido) | 16 % / 11,9 | 16 % / 14,9 | **3 % / 0,9** |

| Pool de 1.024 (no cabe lo visible) | sin nada | + prioridades | + precarga |
|---|---|---|---|
| bloques que faltan por cuadro | 920 | 800 | 801 |
| bloques leídos y tirados | 33.505 | 33 | 147 |

**Qué enseña.** La precarga quita los huecos. Las prioridades no ayudan si todo cabe: lo que falta es lo mismo, en otro
orden. Sirven cuando el pool es pequeño, porque evitan leer bloques para tirarlos.

*Otro paso en falso*: al principio la precarga también funcionaba con el pool lleno y tiró 23.173 bloques. Ahora solo usa
huecos libres o sin usar desde hace 60 cuadros.

**No se hizo**: no expulsar un bloque recién salido de la vista (histéresis). El LRU ya lo cumple: expulsa primero el más
antiguo.

## 5. CUDA Graphs por defecto

Con graphs la GPU decide sola cuánto trabajo hacer y la CPU no espera. Medianas en ms:

| | sin graphs | con graphs |
|---|---|---|
| VIH, `hiz` | 1,237 | 1,036 (−16 %) |
| VIH, `hiz_two_phase` | 1,324 | 1,106 (−16 %) |
| rejilla, `hiz_two_phase` | 2,632 | 2,533 (−4 %) |

Las imágenes son idénticas.

## Antes y después

Tres pasadas intercaladas; `main` con su configuración por defecto (`hiz_probabilistic`, sin graphs).

| Escena | Versión | mediana (ms) | media (ms) | p95 (ms) |
|---|---|---|---|---|
| VIH | `main` | 1,687 | 2,61 | 2,74 |
| VIH | ahora, `hiz_two_phase` (por defecto) | **1,115** (−34 %) | 2,03 | 1,96 |
| VIH | ahora, `hiz` | 1,029 (−39 %) | 1,94 | 1,80 |
| rejilla | `main` | 2,248 | 42,6 | 191 |
| rejilla | ahora, `hiz_two_phase` (por defecto) | **2,561** (+14 %) | 43,0 | 188 |
| rejilla | ahora, `hiz` | 1,988 (−12 %) | 42,0 | 190 |

**En la rejilla la versión por defecto es más lenta que antes.** Es el precio de la imagen correcta en un recorrido que avanza
unos 3 puntos por cuadro, mucho más rápido que una cámara real: casi todo cambia de un cuadro al siguiente y la segunda fase
tiene que recuperar muchos bloques.

## Comprobaciones

* 0 píxeles distintos entre `none` y `hiz_two_phase` en 8 puntos de la rejilla, con la cámara quieta y en movimiento, con
  graphs y sin ellos (incluye los puntos 22, 250 y 502, dentro de la molécula).
* 0 píxeles distintos al cambiar en marcha el método de oclusión, graphs, precarga, prioridades o BVH/octree.
* 12 de 12 programas de pruebas unitarias correctos; `test_prefetch` es nuevo.

## Límites

* La **media** de la rejilla no baja (unos 42 ms). Son los cuadros con la cámara dentro de la molécula, de unos 200 ms,
  donde pocas esferas ocupan toda la pantalla. Se arregla rasterizándolas por tiles como HTB, propuesta que sigue en pie.
* La precarga supone que la cámara sigue recta. En un giro brusco habrá huecos por un momento.
* Los proxies son más grandes que los átomos. `hiz_two_phase` no corrige su aspecto, solo lo que tapan.

## Cómo repetirlo

Los scripts y configuraciones están en [`11-material/`](11-material/): `r.sh` (una ejecución), `times.py` (tiempos),
`pixels.py` (píxeles distintos), `stream.sh` y `missing.py` (bloques que faltan).
