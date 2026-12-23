# 32. Out-of-core: los nodos lejanos también pasan la oclusión

Fecha: 2026-12-23. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs, sobre la [entrada 31](31-listas-de-lo-visible.md).

## El problema

Los contadores de la [entrada 33](33-caja-exacta-y-profundidad.md) dieron una sorpresa. En la célula de 3.803 millones de átomos, los
proxies (las esferas que representan un grupo lejano) probaban **el doble** de píxeles que los átomos: 434 mil millones contra 223 mil
millones en un vuelo. En la mitad de los cuadros hay más de 284.000, y se tapan entre ellos.

La causa: los bloques pasan la prueba de oclusión, pero los nodos dibujados con proxies no la pasaban. Se dibujaban todos los que
estaban dentro de la vista, aunque hubiera una molécula delante.

El plan era hacer antes los niveles de detalle por píxeles. Estos números cambiaron el orden.

## Lo que se hizo (`proxy_occlusion`)

La misma prueba en dos fases que ya usan los bloques:

1. Cada nodo se compara con la profundidad del cuadro anterior. Los que se ven se dibujan y los tapados se apartan.
2. Con lo ya dibujado en este cuadro se vuelven a probar los apartados, y se dibujan los que asoman.

Por eso no puede faltar nada: un nodo solo se descarta si lo tapa algo de este mismo cuadro.

Un detalle importante: un proxy es más grande que su sitio y **sobresale de la caja de su nodo**. La caja que se prueba se agranda con
el radio del proxy mayor de ese nodo, que se calcula al cargar.

Se enciende y se apaga mientras corre (casilla en la GUI o `--toggle proxy_occlusion`). Solo actúa con `hiz_two_phase`.

## Resultados

**Imágenes: 0 píxeles distintos** en 13 cámaras de la rejilla, 13 de HIV y 9 de la célula, con y sin CUDA Graphs. En la célula también
da 0 contra el dibujo **sin ninguna oclusión**.

**Vuelo sobre la célula**, tres vuelos de 12.000 cuadros con la caché del disco vaciada:

| Versión | Mediana (ms) | Media | p95 | Bloques que faltan (media) |
|---|---|---|---|---|
| entrada 31 | 1,81 / 1,81 / 1,81 | 1,82 | 2,29 | 32,0 |
| esta, apagada | 1,81 / 1,82 / 1,82 | 1,83 | 2,30 | 31,8 |
| **esta, encendida** | **1,51 / 1,51 / 1,51** | 1,54 | 2,03 | 41,1 |

Contra el `main` de partida (1,95 y 2,82 ms, medido antes, en la tanda de la entrada 33), las tres entradas juntas bajan la mediana un 23 % y el
p95 un 28 %.

En las escenas pequeñas los dos pasos nuevos costaban 0,03 ms sin ganar nada, porque casi no tienen nodos lejanos. Por eso no se lanzan
si la escena tiene menos de 4.096 nodos internos, y el tiempo queda igual: rejilla 1,149 ms (antes 1,147) y HIV 0,794 (antes 0,803).
Ese límite separa estas escenas de la célula; no se ha buscado el valor justo.

Las comprobaciones de imagen de la rejilla y HIV se hicieron antes de poner ese límite, con la prueba actuando. La tabla del vuelo también
es de antes. La versión final se comprobó aparte: tres vuelos con mediana 1,51 ms y p95 de 2,03 a 2,08, y 0 píxeles distintos en las 9
cámaras de la célula.

## Lo que falló por el camino

* **La primera versión costaba 0,03 ms aunque no hubiera nada que probar, incluso apagada.** Ponía a cero contadores que nadie usaba y
  lanzaba siempre una pasada de esferas cercanas. Ahora los contadores solo se tocan si está encendida, y la pasada va dentro
  de la rama que se salta cuando no hay nodos apartados.
* **Sin CUDA Graphs, la segunda fase vaciaba la lista de esferas cercanas antes de dibujar las de los bloques.** Ninguna imagen lo
  mostró; se vio leyendo el código.

## Niveles de detalle por píxeles: probado y descartado

La propuesta 3 del informe era dibujar 1 de cada 8 átomos, más gordos, en los bloques cuyos átomos miden pocos píxeles. Antes de
construirla se midió cuánto podía ganar, con una versión de usar y tirar que hace solo el dibujo. Dos vuelos por versión:

| Versión | Mediana (ms) | p95 |
|---|---|---|
| sin niveles | 1,51 / 1,51 | 2,04 / 2,06 |
| 1 de 8 si el átomo mide menos de 2 píxeles | 1,51 / 1,55 | 2,08 / 2,10 |
| 1 de 8 si mide menos de 4 píxeles | 1,55 / 1,59 | 2,10 / 2,13 |

**No gana nada**, y eso sin contar la pérdida de calidad. Una explicación posible, sin comprobar: las esferas más gordas tocan más
píxeles y devuelven lo que se ahorra al dibujar menos. Se descarta para el dibujo. Esto no dice nada de otra ventaja posible, leer menos
del disco, que necesitaría guardar los niveles por separado en el archivo.

## Límites

* **Faltan más bloques por cuadro: 41 en vez de 32**, sobre todo en los tramos rápidos. El vuelo tiene los mismos cuadros y ahora dura
  menos, así que el disco tiene menos tiempo entre uno y otro. Donde falta un bloque se ve su esfera de relleno.
* Sin repetir los contadores, no se sabe cuántos píxeles quedan sin probar.
* Los cuadros sueltos de más de 16,7 ms siguen (de 6 a 9 por vuelo, y de 2 a 7 con la entrada 31), sin causa conocida. Con la versión final
  hubo uno de 238 ms en un vuelo, y con una de las versiones de prueba, un vuelo entero sin ninguno: varían mucho de un vuelo a otro.
