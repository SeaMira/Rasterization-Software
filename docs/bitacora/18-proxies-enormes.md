# 18. Out-of-core: los últimos cuadros lentos eran proxies enormes

Fecha: 2026-12-19. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs y precarga.

## El problema

Con las esferas cercanas por tiles ([entrada 17](17-esferas-cercanas-por-tiles.md)), en la escena de 1.093 millones de átomos
quedaban entre 10 y 18 cuadros lentos de 12.000. El cuadro típico tarda menos de 2 ms, y esos llegaban a 40: de más de 500 fps
a 25. Ocurrían con la cámara entre las cápsides, no dentro de ellas.

## Cómo se buscó

Se añadió una medición temporal a cada cuadro: cuánto tarda cada parte en la CPU y en la GPU, cuántos proxies hay y cuántos
píxeles cubre el más grande. (Un *proxy* es una esfera que representa a un grupo de átomos lejanos.) El recorrido es siempre el
mismo, así que se pueden comparar los mismos cuadros entre pasadas.

* La CPU no era: cuando un cuadro es lento, la CPU está esperando a la GPU.
* El disco tampoco: en esos cuadros no falta ningún bloque, o faltan pocos.
* La GPU tardaba en dibujar, y **el tiempo sigue al tamaño del proxy más grande** (correlación 0,985).

| Cuadro | Proxy más grande (píxeles) | Dibujar (ms) |
|---|---|---|
| típico (mediana) | 3.111 | 1,0 |
| 6968 | 69.372 | 10,3 |
| 9107 | 121.204 | 16,8 |
| 6332 | 251.320 | 39,5 |

## Las dos causas

**1. Un solo hilo por proxy.** Es el mismo problema de la entrada 17. Allí se arregló para los átomos, pero se dio por hecho que
los proxies siempre son pequeños en pantalla. Un hilo recorría 250.000 píxeles y el resto de la GPU lo esperaba.

**2. Esos proxies no debían estar ahí.** Un grupo se cambia por sus proxies cuando su caja ocupa menos del 0,5 % de la pantalla.
Al medir la caja se recortaba al borde de la pantalla. Un grupo **cercano** que solo asoma por una esquina daba entonces un
área muy pequeña, y el programa creía que estaba lejos. El resultado eran bolas gigantes falsas:

![Antes, ahora y referencia](18-material/bordes.png)

Izquierda: antes. Centro: ahora. Derecha: referencia, con casi todo dibujado átomo a átomo. Las bolas pequeñas que quedan en el
centro son proxies normales, de grupos que sí están por debajo del 0,5 %.

Es pariente del error de la [entrada 10](10-proxies-cerca-de-la-camara.md): allí fallaban los grupos que llegaban al plano de la
cámara, aquí los que corta el borde de la pantalla. Y ya existía antes: no se notaba porque hace falta un grupo cercano que
asome justo por el borde.

## Los arreglos

1. Los proxies de más de 1.024 píxeles van a la misma lista que las esferas cercanas y se dibujan por tiles. Se apaga con la
   misma opción (`near_tiles`).
2. La caja se mide entera, sin recortarla. La precarga hace la misma cuenta en la CPU (`src/outofcore/prefetch.cpp`) y se cambió
   igual; si no, pediría bloques distintos de los que se van a dibujar.

## Resultados con 1.093 millones de átomos

Las tres versiones seguidas, una pasada de 12.000 cuadros cada una:

| | mediana (ms) | media | p95 | cuadros de más de 16,7 ms | cuadros con huecos al girar | bloques leídos |
|---|---|---|---|---|---|---|
| antes | 1,70 | 2,11 | 5,87 | 10 | 6 % | 106.857 |
| proxies grandes por tiles | 1,46 | 1,49 | 2,46 | 1 | 3 % | 106.966 |
| **y sin recortar la caja** | **1,46** | **1,49** | **2,55** | **1** | **18 %** | **138.171** |

* Lo rápido lo da el primer arreglo. También baja el cuadro típico, porque hay unos 600 proxies de más de 1.024 píxeles en
  casi todos los cuadros, no solo en los lentos.
* El segundo arregla la imagen. No cuesta tiempo, pero hay que leer un 29 % más de bloques: son los átomos que antes tapaba una
  bola falsa. Por eso, al girar, más cuadros tienen algún bloque por llegar (0,6 de media en todo el recorrido).

En las escenas normales, tres pasadas intercaladas, mediana en ms: rejilla de 1,127 a 1,142 (igual, dentro del ruido) y VIH de
1,099 a 1,006.

## El cuadro lento que queda

En cada pasada queda **como mucho uno o dos cuadros** de 60 a 75 ms en un sitio distinto cada vez (450, 2537, 10341, 11989). Su
trabajo es igual al de sus vecinos: mismos bloques, mismos píxeles. El tiempo se va en el paso que comparte la imagen entre CUDA
y OpenGL. En la pasada de la versión anterior no salió ninguno. Como no se repite en el mismo punto, no lo causa la escena. Lo más probable es que
Windows u otro programa use la GPU en ese momento, pero **no está comprobado**. Se podría confirmar con una traza del sistema.

## ¿La imagen es la correcta?

| Comparación | píxeles distintos |
|---|---|
| 1.093 millones, 6 puntos: proxies por tiles contra uno por hilo | 148 de 6,3 millones |
| mismo grupo de puntos, contra la referencia: antes | 959.034 |
| mismo grupo de puntos, contra la referencia: ahora | 805.670 |
| rejilla y VIH normales, 13 puntos: contra `none` y contra la versión sin CUDA Graphs | 0 de 13,6 millones en cada una |
| rejilla y VIH normales, 13 puntos: antes contra ahora | 0 y 530 (en 4 puntos con proxies grandes) |

Los 148 píxeles son el mismo redondeo de la entrada 17. La diferencia con la referencia es grande en los dos casos porque lo
lejano son proxies: eso es lo que se elige con el umbral del 0,5 %. En el punto de la foto baja de 301.223 a 167.335.

## Límites

* La referencia también usa proxies, pero solo por debajo del 0,05 % de la pantalla. Dibujar los 1.093 millones de átomos no cabe.
* Una pasada por variante en la escena grande.
* El archivo estaba en parte en la caché de Windows, por eso hay menos huecos que en la entrada 13.

## Cómo repetirlo

`18-material/diagnostico.patch` añade la medición a la rama `exp/ooc-scale` y `slow.py` lee el `diag.csv` que escribe.
