# 31. Out-of-core: listas del tamaño de lo que se ve

Fecha: 2026-12-23. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs. Se apoya en la
[entrada 33](33-caja-exacta-y-profundidad.md).

## El problema

La memoria de la GPU y el trabajo de cada cuadro tenían una parte que crecía con la **escena entera**, aunque la cámara viera
una fracción pequeña:

* Había unas diez listas con sitio para todos los bloques de la escena. En la célula de 3.803 millones de átomos son 7,4
  millones de bloques, y a la vez se ven 32.000 como mucho.
* Los proxies visibles se copiaban a otra lista, con sitio para todos los proxies de la escena: 20 bytes por cada uno.
* Cada nivel del árbol se lanzaba con tantos hilos como nodos tiene el árbol entero (3,3 millones), y el dibujo de proxies, con
  tantos como proxies tiene la escena (13,8 millones). Casi todos salían sin hacer nada.

Para llegar a escenas mayores, esa memoria hace falta para lo que de verdad crece.

## Lo que se hizo

* **Listas de bloques con un tamaño inicial de 262.144** (`outofcore.max_visible_blocks`; 0 = la escena entera). La GPU cuenta
  siempre cuántos bloques se ven, quepan o no. Si un cuadro ve más de los que caben, las listas crecen a vez y media lo que hizo
  falta, y el programa lo escribe en la consola.
* **De los proxies se guarda el nodo, no el proxy.** La lista tiene 4 bytes por nodo interno, y el dibujo lee los proxies donde ya
  estaban. No se copia nada.
* **Cada nivel del árbol se lanza con los nodos que tiene ese nivel**, que se cuentan una vez al cargar.
* **El dibujo de proxies elige su tamaño en la GPU** según cuántos nodos hay, como ya hacían los bloques.
* **Lo que solo usa un método de oclusión se reserva solo con ese método** (por ejemplo, las listas para ordenar).

No tiene interruptor: hace lo mismo con menos, y la imagen no cambia.

## Resultados

**Imágenes.** 13 cámaras por escena, rejilla y HIV: **0 píxeles distintos** contra `main`. Antes de unirlo con la versión final de
la entrada 33 se comprobó también sin CUDA Graphs, con el mismo resultado.

**Crecimiento de las listas.** Con un límite de prueba de 300 bloques crecieron una o dos veces por ejecución, y cada una
tardó entre 0,3 y 2,9 ms, sin contar la reconstrucción del grafo. Hasta que crecen, uno o dos cuadros pueden salir sin algunos
bloques.

**Memoria de las estructuras de la escena en la GPU**, célula de 3.803 millones de átomos:

| Versión | Memoria |
|---|---|
| Antes | 1.778 MB |
| Ahora | **970 MB** (−45 %) |

**Vuelo sobre la célula**, tres vuelos de 12.000 cuadros con la caché del disco vaciada, intercalados con los de la entrada 33:

| Versión | Mediana (ms) | Media | p95 | Bloques que faltan (media) |
|---|---|---|---|---|
| `main` | 1,95 / 1,95 / 1,95 | 2,03 | 2,82 | 28,1 |
| entrada 33 | 1,89 / 1,89 / 1,90 | 1,92 | 2,46 | 32,1 |
| **entrada 33 + esta** | 1,82 / 1,82 / 1,82 | 1,84 | 2,30 | 30,7 |

En la rejilla y HIV el tiempo no cambia (1,155 y 0,795 ms, frente a 1,152 y 0,791).

## Lo que significan

* Se liberan 808 MB, que pueden ser bloques o más escena.
* Contra `main`, las dos mejoras juntas bajan la mediana un 7 % y el p95 un 18 %.
* Quedan 970 MB que sí crecen con la escena: el árbol, las cajas de los bloques, los proxies y qué proxy sustituye a cada bloque. Son
  unos 0,26 bytes por átomo. Con esta estructura, una escena de 30.000 millones de átomos pediría unos 7,7 GB
  (**esperado**, no medido).

## Límites

* El cuadro más lento de cada vuelo fue de 117, 52 y 65 ms, y en `main` de 37 a 41. Las listas no crecieron en ellos. Los
  cuadros de más de 16,7 ms salen en todas las versiones cada unos 3 segundos y en sitios distintos, pero aquí fueron algo más
  largos y más frecuentes (de 6 a 10 por vuelo, y de 4 a 7 en `main`). No se ha buscado la causa.
* `max_visible_blocks` no tiene que ver con cuántos bloques caben en la GPU (`max_block_pool_slots`), que sigue siendo fijo.
