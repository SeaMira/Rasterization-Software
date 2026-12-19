# 05. Cómo repartir los átomos en bloques: un estudio con simulador

Todos los números de esta entrada son **simulados**. El programa está en `tools/block_quality`.

## La pregunta

El out-of-core guarda los átomos en bloques y solo trae del disco los que hacen falta. ¿Los bloques actuales son buenos?
Si no lo son, ¿basta con ajustar las cajas del octree, hay que cambiar el árbol, o hay que cambiar los bloques?

Se usó un simulador y no el programa real porque permite cambiar una sola cosa cada vez y compararlo todo con un
«ideal»: los bloques que de verdad aportan al menos un píxel.

## Cómo se hacían los bloques

Se ordenan los átomos con el orden Morton y se corta la lista cada 512. El corte no mira dónde está cada átomo. Cuando
la lista salta de una zona a otra, un mismo bloque junta átomos de las dos. Después se coloca cada bloque entero en el
octante donde cae su centroide (el promedio de sus átomos), aunque parte de él esté en otro octante.

## Lo que se comparó

| Nombre | Cómo reparte los átomos |
|---|---|
| Actual | 512 seguidos en orden Morton |
| Octantes exactos | Parte el espacio en 8 hasta que cada cubo tiene 512 átomos o menos; cada cubo es un bloque |
| Octantes con fusión | Igual, pero junta cubos hermanos pequeños mientras quepan en un bloque |
| BVH SAH libre | Parte por el corte de menor costo SAH; los bloques quedan del tamaño que salga |
| BVH SAH, bloques llenos | Igual, pero el corte se mueve al múltiplo de 512 más cercano |

Escenas: la cápside del VIH (PDB 3J3Q, 2.440.800 átomos, hueca), un ribosoma (PDB 4V6X, 237.685 átomos) y una grilla
regular de 551.368 esferas. La cámara da dos vueltas mientras se acerca.

## Resultado 1: los bloques actuales son muy grandes

| Reparto (3J3Q) | Bloques | Ocupación | Diagonal del peor bloque (Å) | Suma de volúmenes (millones de Å³) |
|---|---|---|---|---|
| Actual | 4.768 | 100 % | 950 | 1.128 |
| Octantes exactos | 19.648 | 24 % | 156 | 166 |
| Octantes con fusión | 7.220 | 66 % | 182 | 234 |
| BVH SAH libre | 7.024 | 68 % | 95 | 155 |
| BVH SAH, bloques llenos | 4.768 | 100 % | 112 | 173 |

La ocupación importa porque cada ranura del pool reserva espacio para 512 átomos. Con octantes exactos, tres cuartas
partes del pool quedarían vacías.

## Resultado 2: qué bloques pasan cada prueba

Cámara cerca de la superficie de 3J3Q, media de 40 vistas. «Útiles» son los que aportan algún píxel.

| Reparto | Pasan el frustum | Pasan la oclusión | Útiles | Miles de átomos dibujados |
|---|---|---|---|---|
| Actual | 3.105 | 2.211 | 989 | 1.132 |
| Octantes exactos | 11.569 | 4.557 | 2.280 | 621 |
| Octantes con fusión | 4.412 | 2.393 | 1.188 | 849 |
| BVH SAH libre | 4.254 | 2.196 | 1.164 | 771 |
| BVH SAH, bloques llenos | 2.937 | 1.710 | 913 | 875 |

* **El frustum casi no tiene falsos positivos.** Con los bloques actuales pasan 3.105 cajas y 2.968 tienen de verdad
  algún átomo en la vista. Se esperaba que este fuera el gran problema, y no lo es.
* **La pérdida está en la oclusión**: pasan 2.211 y solo 989 sirven.
* Los bloques llenos con SAH bajan un 23 % los bloques y los átomos que se dibujan, sin gastar más ranuras.
  Lejos de la molécula la mejora es del 17 % y dentro de ella, del 24 %.

## Resultado 3: cambiar solo el árbol no ayuda

Con los bloques actuales, un BVH de 8 hijos hace un 30 % menos de pruebas de cajas que el octree (4.379 frente a
6.294), pero al final pasan los mismos bloques. Las cajas de los nodos del octree ya eran la unión exacta de las cajas
de sus bloques, así que tampoco queda nada que ajustar ahí. **Lo que hay que cambiar son los bloques.**

## Resultado 4: tráfico desde el disco

Recorrido de 160 vistas de 3J3Q con un pool para el 80 % de los átomos. Media de bloques leídos por vista:

| Reparto | Lejos | Cerca de la superficie | Dentro |
|---|---|---|---|
| Actual | 745 | 33 | 2,1 |
| Octantes exactos | 8.374 | 4.160 | 182 |
| Octantes con fusión | 3.187 | 184 | 22 |
| BVH SAH libre | 2.477 | 147 | 20 |
| BVH SAH, bloques llenos | 213 | 28 | 2,4 |

La gran diferencia aparece cuando los bloques necesarios casi caben en el pool: un poco menos de bloques evita que el
LRU expulse lo que va a necesitar enseguida. Si todo cabe, o si no cabe de ninguna manera, la mejora es mucho menor.

## Resultado 5: cajas o esferas para encerrar los bloques

Una esfera que encierra el bloque tiene entre un 35 % y un 74 % más de superficie que su caja, según la escena y el
reparto. Con los bloques SAH llenos, la esfera deja pasar entre un 7 % y un 22 % más de bloques que la caja. Exigir las
dos pruebas a la vez solo quita entre un 0 % y un 2 %. Se eligen las cajas, que además son lo que esperan los RT cores.

## Resultado 6: los representantes lejanos eran demasiado pequeños

De lejos, cada bloque se dibuja como una sola esfera en su centroide. Su radio era el de un átomo, aunque representa a
512. Píxeles de la silueta que faltan:

| Escena | Distancia (en radios de la escena) | Radio de un átomo | Radio según el área del bloque |
|---|---|---|---|
| 3J3Q | 5 | 22 % | 0,1 % (sobra 4,6 %) |
| 3J3Q | 8 | 65 % | 0,1 % (sobra 9,2 %) |
| 3J3Q | 12 | 91 % | 0,0 % (sobra 14,7 %) |
| 4V6X | 12 | 24 % | 0,9 % (sobra 8,9 %) |

«Sobra» son píxeles pintados fuera de la silueta real. Con los bloques SAH sobra mucho menos (1,6 % a 8 radios en
3J3Q), porque su caja se ajusta mejor al contenido.

## Decisión

BVH con SAH, bloques siempre llenos y cajas AABB, y radio de los representantes según el área. El octree se mantiene
como opción para poder comparar.

## Límites

* El Hi-Z del simulador usa la profundidad del mismo cuadro. El programa real usa la del cuadro anterior.
* Solo hay esferas; los enlaces no se incluyeron.
* Son dos moléculas y una grilla, con un tipo de recorrido.
* La construcción SAH no se probó aquí con cientos de millones de átomos.
* Un número menor de bloques no es lo mismo que menos milisegundos: eso se mide en la entrada 04.

## Cómo repetirlo

```powershell
# Bajar 3J3Q.cif.gz y 4V6X.cif.gz de https://files.rcsb.org/download/
cd tools/block_quality
python prepare_scenes.py 3J3Q.cif.gz 4V6X.cif.gz --grid --out-dir out
.\build.bat
out\block_quality.exe blocks out\3J3Q.bin 160 512 0.8
out\block_quality.exe proxies out\3J3Q.bin 512
```
