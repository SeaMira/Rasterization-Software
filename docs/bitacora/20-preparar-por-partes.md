# 20. Out-of-core: preparar escenas que no caben en RAM

Fecha: 2026-12-19. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs y precarga. Archivo en un disco NVMe.

## El problema

La [entrada 13](13-escala-mil-millones.md) mostró que se pueden **dibujar** mil millones de átomos, pero con un truco para
**prepararlos**: se preparaba una cápside y se repetía. Para una escena cualquiera faltaban dos cosas:

1. Preparar necesitaba todos los átomos en RAM. Mil millones son 16 GB solo de posiciones, toda la RAM de esta máquina.
2. Los colores ocupaban 4 bytes por átomo **de toda la escena** en la GPU: 4,4 GB con mil millones.

## La idea

**Preparar por partes.** Se divide el espacio en trozos que sí caben, se prepara cada uno y se unen con un árbol encima:

1. Se cuentan los átomos en una rejilla de 128×128×128. Con esa cuenta se parte el espacio, con la misma regla SAH del BVH,
   hasta que cada parte tiene como mucho 32 millones de átomos.
2. Cada átomo se escribe en el archivo temporal de su parte.
3. Por cada parte: se lee, se borra su temporal, se construye su BVH y se escriben sus bloques. Mientras, se lee la siguiente.
4. Un árbol de hasta 8 hijos une las partes, con sus propios proxies.

Al final se guarda un índice. Si la escena no cambia, el siguiente arranque lo lee y no prepara nada.

**El color viaja con el bloque.** Cada átomo lleva 1 byte: su posición en una paleta de 256 colores. La GPU solo guarda los
colores de los bloques que tiene cargados. Los colores por elemento usan pocos, así que no se pierde nada. Si una escena tuviera
más de 256, se redondean.

**Escenas hechas de moléculas.** Un archivo de texto dice qué moléculas hay y dónde va cada una, con su giro
(`ASSEMBLY_SCENE`, ver `assets/config/README.md`). No es *instancing*: cada átomo colocado se escribe en el disco con su propia
posición. El archivo solo evita guardar mil millones de líneas.

### Lo que se descartó

* **Ordenar todos los átomos en disco (orden Morton externo).** Lee y escribe todo varias veces, y la
  [entrada 04](04-bvh-bloques.md) ya mostró que los bloques Morton son peores que los del BVH.
* **Partes por molécula.** Es fácil cuando hay copias, pero no sirve para una escena en la que las moléculas se mezclan.

## Las escenas

* **Copias**: 448 cápsides del VIH en una rejilla, 1.093 millones de átomos. La misma de la entrada 13.
* **Célula**: 16.000 ribosomas (4V6X, 237.685 átomos), girados al azar y muy juntos: **3.803 millones de átomos**. Es el caso
  difícil que la entrada 13 dejó pendiente: ocupa todo el espacio y las partes cortan moléculas.

![La célula desde los seis puntos de prueba](20-material/celula.png)

Arriba a la izquierda se ve entera; abajo a la derecha, desde dentro de un ribosoma. Las bolas grandes y rosadas son proxies.

## Resultados: preparar

| | copias | célula |
|---|---|---|
| Átomos | 1.093 millones | **3.803 millones** |
| Partes | 64 | 128 |
| Tiempo total | 139 s | **506 s** (8,4 min) |
| · partir el espacio | 3,6 s | 13,9 s |
| · repartir los átomos | 24,4 s | 39,8 s |
| · construir los BVH | 84,1 s | 327,2 s |
| · escribir los bloques | 23,0 s | 113,4 s |
| RAM del programa en el peor momento | 2,0 GB | **3,0 GB** |
| Archivo de bloques | 21,4 GB | 74,6 GB |
| Estructuras en RAM | 245 MB | 839 MB |
| Disco en el peor momento | 21,7 GB | 75,4 GB |
| Segundo arranque: leer el índice | | menos de 1 s |

El tiempo crece casi igual que el número de átomos (3,5 veces más). Los temporales casi no añaden disco, porque cada uno se borra
antes de escribir sus bloques. Dos pasadas de la misma escena variaron bastante: la célula tardó 626 s la primera vez, con 255 s
de escritura de bloques, y la máquina hacía otras cosas a la vez.

**La misma escena da siempre el mismo archivo.** Al principio no era así: los hilos escribían los átomos de cada parte en un
orden distinto cada vez, y los empates del BVH daban otros bloques. La imagen llegaba a cambiar en 66 píxeles entre
dos preparaciones. Ahora cada parte se ordena por número de átomo al leerla, mientras se construye la anterior. Para
una investigación importa: los resultados se pueden repetir. Una prueba lo comprueba.

## Resultados: volar

El mismo tipo de recorrido de 12.000 cuadros, una pasada por escena:

| Átomos | mediana por tramo (ms) | mediana | media | p95 | más de 16,7 ms | cuadros con huecos por tramo | bloques que faltan (media) |
|---|---|---|---|---|---|---|---|
| 19,5 millones (copias) | 0,97 / 1,04 / 1,02 / 1,22 / 1,07 | 1,03 | 1,11 | 1,94 | 0 | 0 / 0 / 0 / 0 / 0 % | 0 |
| 1.093 millones (copias) | 1,52 / 1,43 / 1,25 / 1,58 / 1,36 | 1,42 | 1,53 | 3,06 | 8 | 15 / 10 / 21 / 5 / 0 % | 1,4 |
| **3.803 millones (célula)** | 2,30 / 1,70 / 1,63 / 1,70 / 1,51 | **1,71** | 2,00 | 5,10 | 1 | 53 / 100 / 31 / 92 / 0 % | **936** |

* **La velocidad aguanta**: 195 veces más átomos y el cuadro típico tarda 1,7 veces más, unos 580 fps. El más lento de los
  12.000 tardó 49 ms.
* Los cuadros de más de 16,7 ms cambian de una pasada a otra: 1 y 8 con las copias, 5 y 1 con la célula. Es el resto sin explicar
  de la [entrada 18](18-proxies-enormes.md).
* **Los bloques no llegan a tiempo.** En la célula, en casi todos los cuadros del recorrido falta algo. Se cargaron 164.000
  bloques en unos 24 s: 6.800 por segundo, cerca de 70 MB/s. Un NVMe puede dar mucho más. Hoy **un solo hilo** lee los bloques
  de uno en uno, y ese es el sospechoso principal.
* Ese recorrido cruza toda la célula en 24 s porque va a más de 500 fps. Con la cámara quieta se completa la imagen.

Memoria de la GPU con 3.803 millones: 1,75 GB de estructuras y 0,74 GB de pool y subida. Los colores ocupan 34 MB. Como antes
habrían sido 15 GB, esta escena no cabría.

En las escenas normales no cambia nada. Tres pasadas intercaladas, mediana en ms: rejilla de 1,165 a 1,153 y VIH de 0,960 a
0,983. Es ruido.

## ¿La imagen es la correcta?

| Comparación | píxeles distintos |
|---|---|
| célula completa, 6 puntos, 1.500 cuadros de espera: `hiz_two_phase` contra `none` | 0 de 6,3 millones |
| 16 ribosomas en 4 partes: `hiz_two_phase` contra `none` | 0 de 6,3 millones |
| 16 ribosomas en 4 partes, sin proxies, contra HTB (que no usa partes ni bloques) | 238 de 6,3 millones |
| rejilla y VIH normales, 13 puntos: contra la versión de la entrada 18 | 0 de 13,6 millones |

La tercera es la más importante: HTB dibuja los mismos átomos por un camino del todo distinto, así que las partes no pierden ni
mueven átomos. En esa cuenta se ignora el fondo, que cada versión pinta de otro color. Los 238 píxeles están sueltos; parecen
redondeos de los dos métodos en los bordes, pero no se miraron uno a uno. Con los proxies activados la diferencia es mucho
mayor en las vistas lejanas, porque lo lejano son esferas que representan bloques.

## Límites

* **4.294 millones de átomos**: el número de átomo tiene 32 bits. Para más habría que guardar molécula y posición.
* La célula es un solo tipo de molécula. La cuadrícula de las moléculas se nota de lejos.
* Los elementos y radios salen de la molécula; no hay enlaces, igual que en el resto de esta versión.
* Una pasada por escena grande. El archivo pudo quedar en parte en la caché de Windows.
* Las demás versiones también aceptan estas escenas, pero tienen que caber en memoria: se detienen a partir de 100 millones.

## Lo siguiente

1. ~~**Leer con varios hilos.**~~ **Hecho** en la [entrada 21](21-leer-con-varios-hilos.md): faltan 20 veces menos bloques.
2. Escribir los bloques de una parte mientras se construye la siguiente. Hoy son dos pasos seguidos.

## Cómo repetirlo

```bash
# 4V6X.cif.gz (Protein Data Bank) y el archivo generado van en assets/molecules, junto al ejecutable
python docs/bitacora/20-material/celula.py <molecules>/celula.assembly 20 580 4V6X.cif.gz     # 2 en vez de 20: la pequeña
bash docs/bitacora/20-material/vuelo.sh ninja-release celula celula 12000
python docs/bitacora/20-material/vuelo.py out/study celula
```

La carpeta de los datos es `data_dir` en los `.json` de `20-material`; hace falta cambiarla por una propia, con 80 GB libres.
