# 10. Out-of-core: dentro de la molécula faltaban los átomos cercanos

Fecha: 2026-12-19. Todos los números son **medidos**, en `package_552k`, solo esferas, 1024×1024.

## El problema

Al juntar todas las ramas, la verificación mostró que la media de out-of-core subía de unos 28 a unos 43 ms por cuadro con el
BVH. La mediana casi no cambiaba. Unos 40 cuadros, todos con la cámara dentro de la molécula, pasaban de unos 4 ms a unos 200.
También ocurría con el octree, así que no era culpa del árbol.

## La causa

Cuando un nodo del árbol ocupa muy poca pantalla se dibujan sus proxies (esferas que lo representan) en lugar de sus átomos.
Para saber cuánto ocupa se proyectan las 8 esquinas de su caja, y las que quedaban detrás de la cámara se ignoraban. Si la
cámara está dentro de un nodo, casi todas sus esquinas quedan detrás o fuera: el área salía casi cero y el programa creía que
el nodo estaba lejos.

**El error ya existía antes del BVH, pero no se notaba.** Los proxies viejos eran del tamaño de un átomo, así que los átomos
más cercanos simplemente faltaban y se veía lo que había detrás. Los nuevos tienen el tamaño del bloque, y aparecían como
esferas gigantes que además tardan mucho en dibujarse.

## El arreglo

Si alguna esquina del nodo llega al plano de la cámara, el nodo está cerca y nunca se reemplaza por proxies. Es una línea en
`computeNodeAreaFraction` (`kernels/outofcore/outofcore_kernels.cu`).

## Resultados

Píxeles distintos respecto de HTB:

| Versión | puntos 22, 250 y 502 |
|---|---|
| antes del BVH | 88 % |
| con el BVH, sin este arreglo | 88–89 % |
| con el arreglo | 0,000 % |

Con el arreglo se probaron también el punto 40 (0,000 %) y el 515, donde la única diferencia es el color de fondo, que en
out-of-core es gris y en las otras versiones amarillo. Da lo mismo con BVH, octree, Graphs y sin oclusión.

| Versión | mediana (ms) | media (ms) | p95 (ms) |
|---|---|---|---|
| antes del BVH | 1,85 | 27,9 | 167 |
| con el BVH, sin este arreglo | 2,01 | 43,1 | 187 |
| con el arreglo, BVH | 2,04 | 41,3 | 190 |
| con el arreglo, octree | 2,12 | 38,3 | 190 |
| con el arreglo, BVH y Graphs | 1,96 | 41,2 | 191 |

## Qué significa

* **Los tiempos anteriores de out-of-core dentro de la molécula no valen como referencia**: eran bajos porque no se dibujaba
  todo. Esto incluye las medias y los p95 de las entradas 01 y 04. Las medianas corresponden a vistas desde afuera.
* El costo real de estar dentro de la molécula es de unos 200 ms en los cuadros peores. Viene del rasterizador de esferas, que
  recorre todos los píxeles de cada átomo con un solo hilo. Usar ahí el de HTB pasa a ser una mejora importante.
* En la media, el BVH sale un 8 % más lento que el octree en esta escena (41,3 contra 38,3 ms). No se investigó la causa.

## Por qué no se vio antes

Las comprobaciones de imagen usaban tres poses (0, 195 y la última) y en ninguna la cámara estaba dentro de un nodo que se
cambiara por proxies. Conviene añadir a la verificación las poses 22, 250 y 502.
