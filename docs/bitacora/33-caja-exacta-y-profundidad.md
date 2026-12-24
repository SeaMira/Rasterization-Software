# 33. Out-of-core: probar menos píxeles por esfera

Fecha: 2026-12-23. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs.

## El problema

El dibujo del out-of-core recorre, para cada esfera, un rectángulo de píxeles. En cada píxel calcula un rayo, mira si toca la
esfera y, si la toca, escribe con una operación atómica. Dos cosas sobraban:

* **El rectángulo era demasiado grande.** Tenía un píxel de margen por cada lado. En una esfera que mide un píxel y medio en
  pantalla, ese margen multiplica por varias veces los píxeles probados.
* **El rayo se calculaba siempre**, aunque en ese píxel ya hubiera algo más cerca que toda la esfera.

Es la propuesta 1 del informe "Render diferido y LOD molecular".

## Lo que se hizo

**1. Caja exacta** (`exact_box`). Un píxel pertenece a una esfera cuando su *centro* está dentro. Por eso basta con el tamaño
exacto de la esfera menos medio píxel por lado, más un margen pequeño para el redondeo.

**2. Profundidad primero** (`depth_first`). Antes de calcular el rayo se lee lo que ya hay en el píxel. Si está más cerca que el
punto más cercano de la esfera, se salta. Lo guardado solo puede acercarse, así que leer un valor viejo cuesta trabajo, pero nunca
borra un píxel.

Las dos se encienden y se apagan mientras el programa corre (casillas en la GUI, o `--toggle exact_box,depth_first`).

## Lo que falló por el camino: la caja no estaba donde los rayos

La primera caja exacta cambiaba 3.907 píxeles en HIV (13 cámaras), y 174 eran huecos nuevos. La sospecha era el redondeo del
rayo. Se probó con una intersección más precisa y seguían cambiando 3.014: la sospecha explicaba solo una parte.

**Causa 1: dos cámaras casi iguales.** La caja usaba la matriz de vista y el rayo usaba los ejes de la cámara. La matriz sale de
`lookAt(posición, posición + frente)`, que recupera el frente restando. Lejos del origen esa resta pierde cifras y la vista queda
girada unas centésimas de píxel. El píxel de margen lo escondía. Ahora la caja se calcula en la cámara que los rayos tienen de
verdad (`rayView`). Quedaron 1.220 píxeles.

**Causa 2: el redondeo del rayo.** El rayo resta dos distancias al cuadrado casi iguales. En una esfera de un píxel el error, en
píxeles, vale unas pocas veces ε / (tamaño del píxel a distancia 1)². No depende de la distancia, pero sí de la resolución: al
doblar las filas se multiplica por cuatro. Por eso el margen se calcula con la resolución y no es un número fijo.

Una prueba unitaria con 20.000 esferas (`test_raycast`) mostró que el primer margen elegido, que ya daba 0 píxeles de diferencia
en las imágenes, perdía el 0,8 % de los aciertos a 2.160 filas. Con el definitivo pierde alrededor de uno de cada mil. Esos
"aciertos" son errores del rayo: píxeles que la esfera no toca.

## Resultados

**Imágenes.** 13 cámaras por escena contra `main`, a 1024×1024: **0 píxeles distintos** en la rejilla y en HIV, encendido y
apagado. A 2048×2048, con el margen anterior al definitivo, cambiaban 417 píxeles, casi todos en una cámara. Son esferas de unos
32 píxeles que, al encoger su caja, pasan del dibujo por tiles al dibujo por hilo. Cada kernel redondea distinto en el borde: en
`main`, apagar los tiles ya cambia 1.511 píxeles en esa misma cámara, y con los tiles apagados la diferencia es 0.

**Tiempo por cuadro**, mediana de tres pasadas intercaladas de 1.200 cuadros (ms):

| Versión | Rejilla | HIV |
|---|---|---|
| `main` | 1,072 | 0,983 |
| las dos apagadas | 1,071 | 0,981 |
| solo caja exacta | 1,076 | 0,972 |
| solo profundidad primero | 1,166 | 0,874 |
| **las dos** | **1,152** | **0,791** |

**Vuelo sobre la célula de 3.803 millones de átomos**, tres vuelos de 12.000 cuadros con la caché del disco vaciada:

| Versión | Mediana (ms) | Media | p95 | Bloques que faltan (media) |
|---|---|---|---|---|
| `main` | 1,95 / 1,95 / 1,95 | 2,03 | 2,82 | 28,1 |
| **las dos** | 1,89 / 1,89 / 1,90 | 1,92 | 2,46 | 32,1 |

**Qué se ahorra**, contado con una versión especial del programa ([parche](33-material/contadores.patch)):

| Escena | Píxeles probados por esfera, antes | Ahora | Saltados sin rayo |
|---|---|---|---|
| Rejilla | 247 | 187 | 78 % |
| HIV | 86 | 47 | 80 % |
| Célula, átomos | sin medir | 15 | 81 % |
| Célula, proxies | sin medir | 93 | 73 % |

## Lo que significan

* **La caja sola no ahorra tiempo**, aunque quita entre una cuarta parte y casi la mitad de los píxeles. Calcular un rayo es
  barato. Lo caro es ir a la memoria, y la caja sola no quita escrituras, porque los píxeles que sobraban no tocaban la esfera.
  Junto a la profundidad primero sí ayuda: hay menos píxeles que leer.
* **La profundidad primero no siempre gana.** Mejora un 20 % en HIV y un 13 % los cuadros lentos (p95) de la célula, pero empeora
  un 7 % la mediana de la rejilla. Allí su p95 mejora un poco (de 1,65 a 1,59 ms). No se ha medido por qué.
* **Se probó mirar la profundidad solo en esferas de más de 8 o de más de 24 píxeles.** No arregló la rejilla (1,18 ms en ambos) y no
  mejoró HIV (0,81 y 0,83). Se descartó.
* **Quedan encendidas las dos**, porque el objetivo es la escena grande. Apagadas no cuestan nada.
* **En la célula, los proxies cuestan el doble que los átomos**: 434 mil millones de píxeles probados contra 223 mil millones. Miden
  entre 4 y 16 píxeles, se tapan mucho entre sí y hoy no pasan ninguna prueba de oclusión. Es la siguiente mejora clara.

## Límites

* Faltan algo más de bloques por cuadro (32 en vez de 28). El vuelo tiene los mismos cuadros, pero dura menos, y al disco le queda
  menos tiempo entre uno y otro.
* Los cuadros de más de 16,7 ms aparecen en todas las versiones, en sitios distintos cada vez y cada unos 3 segundos: parecen del
  equipo y no de la escena. En estos vuelos fueron de 4 a 7 en `main` y de 6 a 12 con la mejora; no se ha buscado la causa.
* A 4K y con un campo de visión estrecho el margen crece y la caja exacta ahorra menos. Un rayo más preciso lo evitaría, pero
  cambia los bordes de la imagen, así que se deja aparte.
