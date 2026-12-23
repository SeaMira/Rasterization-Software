# 17. Out-of-core: esferas cercanas dibujadas por tiles

Fecha: 2026-12-19. Todos los números son **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs y pool precargado.

## El problema

Con la cámara dentro de la molécula, algunos cuadros tardaban unos 200 ms. Eran pocos, pero en el recorrido lento de la prueba
de escala (rama `exp/ooc-scale`) sumaban el 61 % del tiempo. Pasaba igual con 19 que con 1.093 millones de átomos, así
que no era un problema de tamaño de la escena.

La causa está en el reparto del trabajo. El raster daba **cada esfera a un solo hilo**, que recorría todos sus píxeles. Con
esferas de pocos píxeles es lo mejor. Pero una esfera que llena la pantalla tiene un millón de píxeles: un hilo trabaja y los
otros 255 de su grupo esperan.

## La idea

Es la de HTB: lo pequeño se dibuja por esfera y lo grande por zonas de la pantalla.

1. El raster calcula el rectángulo de cada esfera. Si tiene más de 1.024 píxeles no la dibuja: la apunta en una lista.
2. Después, cada zona (*tile*) de 16×16 píxeles tiene su grupo de 256 hilos, uno por píxel. El grupo lee la lista, se queda con
   las esferas que tocan su zona y cada hilo prueba su rayo con ellas.

Así ningún hilo tiene más trabajo que el de un píxel. Además, una zona salta las esferas que están enteras detrás de lo que ya
tiene dibujado.

Con `hiz_two_phase` el paso se hace dos veces, una por fase. La primera va antes de construir el Hi-Z, para que las esferas
cercanas también tapen.

## Por qué no se copió HTB tal cual

HTB escribe un par (tile, esfera) por cada zona que toca cada esfera, ordena los pares y cuenta los de cada zona. Conviene
cuando hay muchas esferas y cada una toca pocas zonas. Aquí es al revés: son pocas y cada una puede tocar las 4.096 zonas. Los
pares serían muchos y la lista es corta, así que cada zona la lee entera. Eso evita el buffer de pares, el orden, el conteo y
el riesgo de que los pares no quepan. No se midió la otra variante dentro del out-of-core.

La lista admite 65.536 esferas (1 MB). Las que no quepan se dibujan como antes: la imagen sigue bien, solo que más lento.

## Resultados

Recorrido de 480 cuadros, mediana de tres pasadas intercaladas, en ms:

| Escena | Versión | mediana | media | p95 | peor cuadro | cuadros de más de 10 ms |
|---|---|---|---|---|---|---|
| rejilla | antes | 2,250 | 44,00 | 186,6 | 213 | 165 |
| rejilla | **por tiles** | **1,143** | **1,22** | **1,8** | **2,7** | **0** |
| VIH | antes | 1,117 | 2,88 | 2,1 | 205 | 8 |
| VIH | **por tiles** | **1,098** | **1,11** | **1,7** | **3,2** | **0** |

* En la rejilla la media baja 36 veces, y en el VIH 2,6 veces.
* Desde fuera casi no hay esferas grandes: la mediana del VIH no cambia, o sea que el paso nuevo no se nota cuando no hace falta.
* La rejilla era 14 % más lenta que la versión anterior a la [entrada 11](11-oclusion-y-streaming.md) (2,248 ms). Con esto
  queda 49 % por debajo, comparando mediciones hechas en momentos distintos.

### Con más de mil millones de átomos

Recorrido lento de la prueba de escala (448 copias del VIH, 21,9 GB en un disco NVMe, 12.000 cuadros, una pasada):

| 1.093 millones de átomos | mediana | media | p95 | peor cuadro | cuadros de más de 16,7 ms | parte del tiempo |
|---|---|---|---|---|---|---|
| antes | 1,79 | 5,58 | 6,79 | 205 | 390 | 61 % |
| **por tiles** | **1,65** | **2,11** | **5,83** | **63** | **18** | **2 %** |

Dentro de la cápside, el último tramo, la mediana baja de 5,27 a 1,68 ms. Los 18 cuadros lentos que quedan no son de los átomos:
casi todos están fuera de las cápsides, y algunos salen en el mismo punto y con el mismo tiempo que antes (unos 39 ms). La
causa, proxies enormes, se encontró y arregló en la [entrada 18](18-proxies-enormes.md).

### Qué aporta cada parte

| Variante | rejilla, media (ms) | VIH, media (ms) |
|---|---|---|
| antes | 44,00 | 2,88 |
| solo descartar las esferas que contienen a la cámara | 43,24 | 2,89 |
| tiles, sin descartar por profundidad | 1,241 | 1,114 |
| tiles, descartando por profundidad | 1,217 | 1,109 |

Casi todo lo da el reparto por tiles. El descarte por profundidad añade un 2 % en la rejilla. El primer atajo no servía y se
quitó.

### El umbral

Una sola pasada por valor, media en ms y peor cuadro entre paréntesis:

| Píxeles | 64 | 256 | **1.024** | 4.096 | 16.384 |
|---|---|---|---|---|---|
| rejilla | 1,61 (21) | 1,50 (21) | **1,26 (7)** | 1,60 (3,5) | 2,87 (8,7) |
| VIH | 2,95 (205) | 1,20 (3,4) | **1,12 (3,2)** | 1,13 (3,3) | 1,21 (5,4) |

Entre 256 y 4.096 da casi lo mismo. Con 64 hay demasiadas esferas en la lista, y en algún cuadro se llena y vuelve el problema.

## ¿La imagen es la misma?

Se compararon 13 puntos de cada recorrido, varios dentro de la molécula (13,6 millones de píxeles por escena).

| Comparación con la versión por tiles | rejilla | VIH |
|---|---|---|
| tiles sin ningún descarte | 0 | 0 |
| sin oclusión (`none`) | 0 | 0 |
| sin CUDA Graphs | 0 | 0 |
| raster anterior | 73 | 59 |

Las diferencias con el raster anterior son píxeles sueltos en el borde exacto de una esfera, donde el rayo apenas la roza. Van
en los dos sentidos: a veces la esfera aparece en una versión y a veces en la otra. Son redondeo, porque el compilador ordena
las cuentas de otro modo en cada kernel. La prueba es la primera fila: quitar todos los descartes no cambia ni un píxel, así
que el método no pierde nada.

## Límites

* El umbral y la lista se probaron solo a 1024×1024. En 4K habrá más esferas por encima del umbral.
* El contador de esferas dibujadas cuenta las cercanas que conservan algún píxel **al final** de su paso; antes contaba las que
  ganaban un píxel en algún momento. El número puede bajar sin que cambie la imagen.

## Cómo repetirlo

Se enciende y apaga en la GUI ("Draw near spheres by tiles") o con `--toggle near_tiles`. Apagado no se lanza el paso nuevo y la
imagen es idéntica a la de antes (0 píxeles). Scripts y configuraciones en [`11-material/`](11-material/): `r.sh`, `times.py` y
`pixels.py`.
