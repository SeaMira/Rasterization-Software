# 36. Out-of-core: bloques comprimidos y lecturas de varios bloques

Fecha: 2026-12-23. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs, con las entradas 31 a 33 ya en `main`.

## El problema

Al ir más rápido, el disco tiene menos tiempo por cuadro y faltan más bloques. Antes de tocar nada se midió cuánto se podía ganar.

**Primero, un error de medida.** El archivo de prueba de la célula (`20-material/celula.json`) fija 256 pedidos por cuadro. El programa usa
1.024 desde la [entrada 23](23-giros-rapidos-y-disco.md). Los vuelos de las entradas 31 a 33 llevaban ese límite viejo, así que sus bloques que
faltan salen altos. Las comparaciones entre versiones valen, porque todas lo tenían.

**Después, el techo.** Se repitió el vuelo con los bloques ya en la memoria de Windows, que es como tener un disco perfecto:

| Pedidos por cuadro | Faltan, leyendo del disco | Faltan, desde la memoria |
|---|---|---|
| 256 | 41 / 37 | 31 / 32 |
| 1.024 | 21 / 22 / 18 | 7 / 7 / 7 |

Con 256, mejorar el disco casi no servía. Con 1.024 el disco sí es el freno.

## Qué le conviene al disco

32 hilos leyendo sitios al azar del archivo, en el NVMe (Kingston NV2):

| Tamaño de cada lectura | Lecturas por segundo |
|---|---|
| 10.780 bytes (el bloque de antes) | 52.000 |
| 8.192, al principio de una página | 70.000 |
| 4.096, en cualquier sitio | 70.000 |
| **4.096, al principio de una página** | **88.000** |

Lo mejor es que un bloque sea **una sola página de 4 KB**. Son 8 bytes por átomo en vez de 21.

También se probó leer sin la caché de Windows. En este disco fue entre 2 y 30 veces más lento en casi todos los casos. Descartado.

## Lo que se hizo

### Bloques comprimidos (`compact_blocks`)

* **Los átomos se guardan en el orden de su número.** Los vecinos en la cadena están cerca en el espacio. Basta guardar
  el salto de uno al siguiente, que es corto. El número también es un salto pequeño.
* **Las posiciones van en pasos de 1/4096 Å.** El error es de 0,00012 Å como mucho. Los archivos PDB dan tres decimales (0,001 Å). El paso es
  una potencia de dos, así que a más de 2.048 Å del origen la posición queda igual que antes.
* **El radio y el color van en una tabla por bloque.** En la célula hay 4 o 5 combinaciones distintas por bloque.
* **Cada 32 átomos se elige con cuántos bits se escriben.**
* **Ningún bloque toca una página más de las que necesita.** Por eso queda un poco de espacio vacío entre ellos.

Si un bloque no se puede guardar así (más de 256 combinaciones, radios diminutos, coordenadas enormes), se guarda exacto. El propio archivo
puede mezclar los dos tipos.

Se cambia con `outofcore.compact_blocks`, en el panel o con `--toggle compact_blocks`. Cambiarlo prepara otra vez la escena.

### Varios bloques con una lectura (`read_together`)

De los bloques que se piden, muchos son vecinos en el archivo: van en grupos de 1,8 de media. Ahora un hilo que va a leer un bloque se
lleva también los vecinos que estén pedidos, hasta 8. Con 1 se leen de uno en uno, como antes. Se cambia en marcha.

## Resultados

**Tamaño**: la célula de 3.803 millones de átomos pasa de 74,6 a **28,3 GB**; son 8 bytes por átomo, contando los huecos. HIV pasa de 49,0 a 18,6 MB.

**Vuelo sobre la célula**, seis vuelos de 12.000 cuadros por versión, intercalados y con la caché del disco vaciada:

| Versión | Bloques que faltan (media por vuelo) | Pico (el peor vuelo) | Mediana (ms) |
|---|---|---|---|
| exactos (`main`) | 36,7 / 36,8 / 37,6 / 35,3 / 34,3 / 34,8 | 4.742 | 1,47–1,55 |
| comprimidos, de uno en uno | 12,4 / 14,7 / 13,8 / 15,9 / 15,5 / 15,0 | 1.593 | 1,47–1,56 |
| **comprimidos, hasta 8 juntos** | **9,5 / 9,9 / 9,6 / 8,4 / 9,9 / 9,7** | **1.275** | 1,39–1,55 |
| *techo: comprimidos y ya en memoria (un vuelo)* | *6,3* | *939* | *1,52* |

Faltan casi **cuatro veces menos** bloques y el tiempo por cuadro no cambia. Queda poco por ganar en el disco: de 10 a 6.

**Cuidado con comparar tandas.** Los bloques exactos daban unos 20 el mismo día, antes de escribir el archivo nuevo, y 36 después. El disco se
volvió más lento: el archivo viejo pasó de 52.000 a 41.000 lecturas por segundo. No se sabe por qué; escribir decenas de GB pudo influir.
Por eso solo valen los vuelos intercalados. ¿Y si el archivo nuevo ganara solo por ser reciente? Con lecturas iguales es
entre un 4 y un 13 % más rápido que el viejo. Eso no explica cuatro veces.

**Escenas pequeñas** (tres pasadas, mediana): rejilla 1,151 → 1,152 ms; HIV 0,803 → 0,815 ms, dentro de lo que varía entre pasadas. El orden nuevo de los
átomos dentro del bloque no se nota.

**Preparar la célula** tardó 739 s, contra 506 en la [entrada 20](20-preparar-por-partes.md). La diferencia está en repartir los átomos en archivos
temporales (217 s contra 40), que no ha cambiado; en un intento anterior de esa misma noche tardó 37. Escribir los bloques, que
ahora comprime, tardó 106 s contra 113.

## ¿La imagen es la correcta?

| Comparado con los bloques exactos | Píxeles distintos |
|---|---|
| rejilla, 13 cámaras | 0 |
| HIV, 13 cámaras | **98.753** de 13,6 millones |
| célula, 9 cámaras | 3.550 de 9,4 millones; 3.542 son de la vista lejana |
| rejilla y HIV con `compact_blocks` apagado | 0 |

Los de HIV parecían un error grave. No lo son, y la causa es interesante.

Los píxeles distintos están sueltos, en los bordes de las esferas. Un movimiento de 0,00012 Å no puede cambiar tantos. Se hizo una versión
de prueba que calcula el choque del rayo con la esfera en **doble precisión**, y se comparó todo con ella en HIV:

| Comparado con doble precisión y bloques exactos | Píxeles distintos |
|---|---|
| doble precisión, comprimidos | **412** |
| el programa normal, exactos | 124.639 |
| el programa normal, comprimidos | 124.368 |

* **El redondeo cambia de verdad 412 píxeles** de 13,6 millones.
* **El programa ya se equivocaba en unos 124.600** píxeles de borde, con bloques exactos. La fórmula resta dos números muy grandes
  y casi iguales, y lejos de la cámara se pierden los decimales. Cambiar un poco la posición reparte ese ruido de otra manera, sin aumentarlo.

![Bordes en HIV: exactos, comprimidos y píxeles distintos](36-material/bordes.png)

## Lo siguiente

1. **Arreglar esa fórmula.** Hay una forma conocida de evitar la resta (Haines y otros, *Precision Improvements for Ray/Sphere Intersection*, Ray
   Tracing Gems, 2019). La usan todas las versiones con CUDA y OptiX, así que cambiaría sus imágenes de referencia. No se ha tocado.
2. **Mandar los bloques comprimidos a la GPU** y abrirlos allí. Cabrían más del doble en la misma memoria. No se ha medido.

## Límites

* Un archivo preparado antes de esta entrada no sirve: el programa lo rechaza y prepara la escena otra vez **en la misma carpeta**.
* Los vuelos son en un solo disco NVMe. En uno mecánico no se ha probado; ahí leer vecinos juntos debería ayudar más.
* No se midió `read_together` con bloques exactos.
* El límite de 8 bloques por lectura no se ha afinado.
* Siguen los cuadros lentos sueltos (de 2 a 17 por vuelo), también con los bloques en memoria.

## Repetirlo

```bash
# <carpeta>: donde se preparó la célula. Usa los builds de out/build/<preset>; WARM=1 no vacía la caché.
bash docs/bitacora/36-material/vuelo.sh <preset> <nombre> <carpeta> read_together=8
python docs/bitacora/23-material/vuelo_resumen.py <nombre>
# lecturas.cpp: <archivo> <hilos> <bytes> <alineación> <b|r|u> <segundos>.  tamano.py: solo lee archivos exactos.
```
