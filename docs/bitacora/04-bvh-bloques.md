# 04 – BVH con SAH que define los bloques, y proxies lejanos

Rama `feat/ooc-bvh` (apilada sobre el PR #20). Pipeline: `cuda_outofcore_pipeline`.
Este documento separa lo **medido** (en esta máquina, con este código) de lo
**predicho** (simulador, solo para decidir el diseño) y de lo que es una
**extrapolación**. Si algo no está medido, lo dice.

## 1. Glosario (palabras técnicas, una vez)

- **Átomo / esfera**: cada átomo se dibuja como una esfera (centro y radio).
- **Bloque**: grupo de 512 átomos que se lee del disco y se sube a la GPU de una vez. Es la unidad del *streaming*.
- **Out-of-core**: la escena no cabe en la memoria de la GPU; se guardan los bloques en disco y se cargan solo los que se ven.
- **AABB** (*axis-aligned bounding box*): caja alineada con los ejes que contiene un conjunto de átomos (con sus radios).
- **Octree**: árbol que divide el espacio en 8 cubos, y cada cubo en 8 más, etc.
- **Código Morton**: un número que ordena puntos 3D a lo largo de una curva en Z; puntos cercanos en el espacio quedan cercanos en el orden.
- **BVH** (*bounding volume hierarchy*): árbol donde cada nodo tiene la caja que contiene a todo lo que hay debajo.
- **SAH** (*surface area heuristic*): regla para partir un nodo en dos: se elige el corte que minimiza `área(caja izq) × cuántos(izq) + área(caja der) × cuántos(der)`. Es una estimación de cuánto trabajo costará recorrer el árbol con un rayo o una cámara.
- **Bin**: cada cubeta de un histograma; con 64 bins se prueban solo 63 cortes por eje en vez de uno por átomo.
- **Frustum culling**: descartar lo que está fuera del volumen que ve la cámara.
- **HiZ** (*hierarchical depth*): imagen de profundidades del frame anterior en baja resolución; un bloque cuya caja está detrás de todo lo dibujado en su zona no hace falta.
- **LOD / proxy**: para algo lejano se dibuja una esfera grande que representa a muchos átomos (el proxy) en vez de todos.
- **Pool de bloques**: los slots de la GPU donde viven los bloques cargados; se expulsa (*evicción*) el menos usado cuando faltan.
- **Hi-Z ideal**: en el simulador, el conjunto de bloques que de verdad aportan algún píxel; es una cota inferior de lo que cualquier prueba de oclusión podría conservar.

## 2. El problema

Los bloques eran tandas de 512 átomos consecutivos en orden Morton. Esa tanda puede cruzar varios
octantes del octree: el árbol se construía **después**, repartiendo bloques ya formados por su
centroide. Medido con la cápside del VIH (3J3Q, 2 440 800 átomos, radios de van der Waals):

| | octree (bloques Morton) |
|---|---|
| diagonal de la caja del peor bloque | 1121,9 Å (del orden del tamaño de la molécula, que mide ≈ 1100 Å de alto) |
| área media de la caja de un bloque | 17 866 Å² |

Como la caja de un nodo ya era la unión exacta de las cajas de sus bloques, apretar el árbol no
mejora nada: hay que cambiar **los bloques**. Una caja enorme se ve desde casi todas las vistas, así que
el bloque se pide al disco y se dibuja aunque casi todos sus átomos estén fuera de la vista o tapados.

Segundo problema, los proxies lejanos: cada bloque lejano era una esfera con el radio **medio de un átomo**
(≈ 1,6 Å), sin importar que representara 512 átomos. Una molécula lejana quedaba casi vacía (sección 6).

## 3. La idea

1. Partir los **átomos** (no los bloques) con un SAH de arriba hacia abajo, y hacer que cada corte deje un número de
   átomos que sea múltiplo de 512. Se sigue hasta un solo bloque. Así los bloques son las hojas del árbol: todos
   llenos salvo el último, compactos, y numerados en el orden del árbol (vecinos en el espacio = vecinos en disco).
2. Convertir el árbol binario en nodos de hasta 8 hijos (menos niveles, menos lanzamientos de kernel por frame) en el
   mismo formato `OocOctreeNode` de siempre. Los kernels de la GPU **no cambiaron**.
3. Proxies con el radio de un disco de la misma área que el bloque.

## 4. Qué se probó y se descartó

- **Bloques de tamaño libre** (SAH sin ajustar a múltiplos de 512, simulador): menos área, pero 7024 bloques en vez de 4768 con
  relleno medio 68 %. Se descartó porque rompe la regla "todos los bloques llenos" que necesitan los pasos futuros
  (ranuras de tamaño fijo para un GAS de OptiX) y gasta más disco y más slots.
- **Octantes exactos / octantes con fusión** (simulador): 19 648 bloques con relleno 24 %, o 7220 con relleno 66 %. Descartados por lo mismo.
- **Posición del proxy en el centro de la caja** en vez del centroide de los átomos: en el simulador deja más píxeles de más
  (con factor 0,8: 3,3–6,5 % de más frente a 1,1–3,4 %) sin que falten menos. Se mantiene el centroide.
- **Selección del k-ésimo con `std::nth_element` serial** para los nodos grandes: con 1e9 átomos serían minutos solo en los primeros niveles.
  Se reemplazó por una selección por histogramas en paralelo (sección 5).
- **Pool de hilos nuevo por cada bucle paralelo** (`std::thread` por llamada): hay cientos de miles de bucles cortos; se usa un pool persistente.
- **OpenMP**: el objetivo `cuda_outofcore_pipeline` no lo enlaza; se usó `std::thread` para no tocar la configuración de compilación.
- No se recalibró el factor 0,8 del proxy más allá del barrido de la sección 6 (ver ahí).

## 5. Cómo funciona, paso a paso

`OocConfig::hierarchy` (`outofcore.hierarchy`: `"bvh"` por defecto o `"octree"`) elige el constructor.

**BVH** (`src/outofcore/bvh_builder.cpp`, `buildBvhOrder`):
1. `order[i] = i` (4 B por átomo) y un arreglo borrador del mismo tamaño solo mientras se parten nodos grandes.
2. Para un rango de átomos: se calculan los límites de los centroides, se reparten en 64 bins por eje (cuenta y caja con radios de cada bin)
   y se barren los 63 cortes de los 3 ejes con costo `área(izq) × ceil(n_izq/512) + área(der) × ceil(n_der/512)`.
3. El corte ganador da un número de átomos a la izquierda; se redondea al múltiplo de 512 más cercano (entre 1 bloque y n−1).
4. Se ponen a la izquierda **exactamente** los k átomos de menor coordenada en ese eje (selección del k-ésimo valor por histogramas
   de 256 bins que se van estrechando, y un reparto en un solo paso; los iguales se reparten en orden). Si todos los centroides
   coinciden en todos los ejes o todos caen en un bin, se parte por la mitad; más allá de profundidad 64 también (acota la profundidad).
5. Nodos con más de 131 072 átomos: se parten de uno en uno con todos los hilos dentro del nodo. Los más pequeños se copian a un
   arreglo local (20 B por átomo) y un hilo construye todo el subárbol; subárboles distintos van en paralelo. Los niveles bajos leen memoria contigua.
6. El árbol binario no se guarda: basta, por nodo en pre-orden, cuántos bloques tiene a la izquierda (`split`, 4 B). Con eso el hijo izquierdo es `o+1`
   y el derecho `o+2·split[o]`.
7. Escritura del archivo de bloques en streaming (como antes). Dentro de cada bloque los átomos se ordenan por Morton local.
8. `buildBvhHierarchy`: caja de cada nodo binario = unión de las cajas de sus bloques; se colapsa a 8 hijos abriendo siempre el hijo de mayor área;
   un subárbol de `blocks_per_leaf` (4) bloques o menos es una hoja. `blockIndexBuffer` es la identidad.

**Profundidad real**: `PreprocessResult::treeDepth` (hoja más profunda) reemplaza a `max_octree_depth` para decidir cuántos niveles recorre el BFS de la GPU
(`m_treeDepth` en `outofcore_renderer.cpp`). Antes, un `max_octree_depth` menor que el árbol real habría cortado el recorrido; la cola ya se dimensionaba por el número de nodos.

**Proxies** (`preprocessor.cpp`): `r = sqrt(0,8 × superficie_caja / 6 / π)`. Al submuestrear a 64 el área de los descartados pasa a los
que quedan (equivale a multiplicar el radio por `sqrt(n/kept)`). Solo los nodos internos guardan proxies (el recorrido nunca dibuja los de una hoja; esto
reduce el buffer LOD).

## 6. Cómo se midió

Máquina: AMD Ryzen 5 5600X (6 núcleos, 12 hilos), NVIDIA GeForce RTX 5070 Ti (16 GB), controlador 610.88, Windows 10, MSVC + CUDA 13.3,
configuración Release. La GPU y el CPU se compartían con otros trabajos (el lock global de GPU serializa los renders, pero no el CPU): por eso cada resultado de
`run_one.ps1` guarda la carga de CPU antes y después (`result.json`), se intercalaron octree y bvh y se hicieron 3 repeticiones.

Escenas: `package_552k` (rejilla 83³, 552 008 esferas), 3J3Q (cápside del VIH, 2 440 800 átomos, PDB, `space_filling`), 4V6X (ribosoma, 237 685 átomos, `space_filling`).
Los archivos mmCIF se copian a `assets/molecules` del directorio de build (no están en el repositorio).

Comandos (desde la raíz del repo, PowerShell):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Targets cuda_outofcore_pipeline -Jobs 8
# imágenes y oclusión
.\verification\run_one.ps1 -Target cuda_outofcore_pipeline -Config package_552k_ooc_none -OutDir out/A -Frames 120 -Poses 0,195,-1
python verification/check_ooc_occlusion.py out/C_bvh --configs package_552k_ooc_hiz package_552k
# tablas (480 fotogramas, cámara determinista; estadísticas por lote en un CSV con stats_accumulate_frames=100000)
.\verification\run_one.ps1 -Target cuda_outofcore_pipeline -Config out/cfgD/D_3j_bvh.json -OutDir out/D_r1 -Frames 480 -Poses 0
# preprocesado (CPU): tiempo, pico de memoria privada y calidad de bloques
cmake --build out/build/ninja-release --target ooc_preprocess_bench
ooc_preprocess_bench.exe atoms.bin bvh      # atoms.bin = float4 (x,y,z,radio); "atoms.bin*20" copia la escena 20 veces
```

Los D_*.json son las configs `package_552k_ooc_evict` (pool 256), `loaded_3j3q` (pool 2048) y `loaded_4v6x` con
`max_block_pool_slots: 128`, con `hierarchy` y las claves de estadísticas puestas. Las estadísticas por fotograma incluyen los 60 de calentamiento.

**Vista lejana.** La cámara del viewer tiene el plano lejano fijo en 1000 y 3J3Q mide ~1200 Å, así que a 8 o 12 radios la escena entera se recorta.
Para medir se usaron copias de 3J3Q con las coordenadas multiplicadas por 0,2 (con radios por defecto = 0,2 × van der Waals, es la misma escena
reducida: anillos 3, 5 y 7, a 2,9 / 4,9 / 6,9 radios de escena) y por 0,1 (los átomos quedan el doble de grandes en proporción; anillos 8 y 12, a 7,8 y 11,8 radios).
Las copias reducidas se hicieron leyendo `3J3Q.cif.gz` y reescribiendo las líneas `ATOM` con `Cartn_x/y/z` multiplicados por la escala (el resto de columnas igual; se corta el archivo tras el bucle de átomos):

```python
import gzip
cols = []; inloop = False
with gzip.open("3J3Q.cif.gz", "rt") as f, open("3J3Q_s20.cif", "w") as out:
    for line in f:
        if line.startswith("_atom_site."): cols.append(line.split(".")[1].strip())
        if line.startswith(("ATOM", "HETATM")):
            if not inloop: inloop = True; ix = [cols.index(c) for c in ("Cartn_x", "Cartn_y", "Cartn_z")]
            t = line.split()
            for i in ix: t[i] = "%.3f" % (float(t[i]) * 0.2)
            out.write(" ".join(t) + "\n")
        elif inloop: break
        else: out.write(line)
```

Config: la de `loaded_3j3q_far` con `scene.file` = la copia reducida, `view.representation` = `default`, `interleave_z` = `radius_factor` = 8 (×0,2) o 12 (×0,1);
las poses son `99,195,291` (×0,2) y `339,531` (×0,1) (anillo i, ángulo 0, altura 3: índice `(i−1)·48 + 3`).

El dibujo completo de referencia es `cuda_hybrid_binning_pipeline` con la misma config (dibuja todas las esferas, sin LOD). "Falta" = píxeles de la referencia
que el out-of-core deja vacíos; "sobra" = píxeles que dibuja de más; ambos como % de los píxeles de la referencia.

## 7. Resultados medidos

### 7.1 Imágenes

| comparación | escena | poses | píxeles distintos (canal > 8) |
|---|---|---|---|
| octree nuevo vs ejecutable anterior (octree) | `package_552k_ooc_none`, `loaded_1aga` | 0, 195, −1 | 0,000 % en las 6 |
| bvh vs octree, oclusión `none` | `package_552k_ooc_none`, `loaded_1aga` | 0, 195, −1 | 0,000 % en las 6 |
| bvh vs octree, `hiz` | `package_552k_ooc_hiz` | 0, 195, −1 | 0,000 % en las 3 |

`check_ooc_occlusion.py out/C_bvh --configs package_552k_ooc_hiz package_552k`: 0,000 % de píxeles cubiertos que faltan en las 6 imágenes (límite 0,05 %).
`package_552k_ooc_evict` (pool 256): 11 155 subidas, 10 899 evicciones, 15 bloques descartados, sin fallos. Ojo: esas poses no dibujan proxies (la molécula
pequeña y el paquete están cerca), así que no prueban los proxies; para eso es la sección 7.4.

### 7.2 Preprocesado (CPU, 12 hilos; mediana de 3 ejecuciones, de 2 en 48,8 M)

48,8 M = 20 copias de 3J3Q en una rejilla (sintética). "pico extra" = bytes privados del proceso por encima de antes de llamar a `preprocess`.

| escena | átomos | octree total | bvh total | octree pico extra | bvh pico extra |
|---|---|---|---|---|---|
| rejilla (≈552 k) | 551 368 | 30 ms | 64 ms | 9 MiB | 13 MiB |
| 3J3Q | 2 440 800 | 148 ms | 278 ms | 38 MiB | 31 MiB |
| 3J3Q ×20 | 48 816 000 | 2 814 ms | 7 187 ms | 744 MiB | 375 MiB |

Desglose en 3J3Q ×20: octree = orden Morton 1040 ms + bloques/archivo 1526 ms; bvh = orden SAH 3648 ms + bloques/archivo 3386 ms (el archivo es de ~1 GB;
el bvh ordena los átomos dentro de cada bloque, y su lectura de átomos es menos coherente). Con 1 hilo (`OOC_THREADS=1`) el bvh tarda 756 ms (3J3Q) y 20 081 ms (3J3Q ×20).

**Extrapolación, no medida**: el bvh con 12 hilos tardó ≈ 0,15 µs/átomo a 48,8 M; a 1e9 de átomos serían del orden de 2–3 minutos solo en el
orden (el log2 de más niveles lo encarece algo), frente a ≈ 1 minuto del octree. La memoria extra del bvh fue 7,9 B/átomo y la del octree 16 B/átomo. No se probó 1e9.
Se mantuvo la construcción SAH directa sobre átomos (no hizo falta empezar desde celdas Morton gruesas).

### 7.3 Calidad de los bloques (mismas ejecuciones del banco)

| escena | constructor | bloques | nodos | prof. | área media caja | volumen total de cajas | diagonal máxima |
|---|---|---|---|---|---|---|---|
| rejilla | octree | 1077 | 585 | 3 | 3694 | 18,0 M | 231,3 |
| rejilla | bvh | 1077 | 389 | 3 | 1694 | 4,79 M | 35,1 |
| 3J3Q | octree | 4768 | 3962 | 5 | 17 866 | 1106 M | 1121,9 |
| 3J3Q | bvh | 4768 | 2149 | 4 | 6764 | 173 M | 111,8 |
| 3J3Q ×20 | octree | 95 344 | 60 631 | 7 | 20 018 | 36 256 M | 3574 |
| 3J3Q ×20 | bvh | 95 344 | 41 150 | 6 | 6853 | 3599 M | 482,8 |

El número de bloques no cambia (todos llenos). La diagonal de 3J3Q pasa de 1122 a 112, como predecía el simulador (950 → 112 con otro cálculo de la caja).

### 7.4 Pipeline: culling, streaming y tiempo de fotograma

Medianas de 3 ejecuciones intercaladas. Conteos = media por fotograma. "Tras frustum" y "tras oclusión" son bloques (`avg_numVisible`, `avg_numFiltered` del CSV;
oclusión `hiz_probabilistic`). Subidas/evicciones/descartes: totales de la ejecución (60 + 480 fotogramas). Tiempo de preprocesado = orden + bloques + jerarquía, en el arranque.

| escena (pool) | | tras frustum | tras oclusión | requests | subidas | evicciones | descartados | átomos dibujados |
|---|---|---|---|---|---|---|---|---|
| package_552k (256 de 1079) | octree | 585 | 171 | 89,0 | 35 740 | 35 484 | 458 | 19 449 |
| | bvh | 552 | 195 | 108,6 | 43 112 | 42 856 | 762 | 24 180 |
| 3J3Q (2048 de 4768) | octree | 1471 | 1181 | 165,1 | 71 910 | 69 862 | 0 | 131 278 |
| | bvh | 1395 | 1152 | 167,8 | 67 893 | 65 845 | 0 | 124 531 |
| 4V6X (128 de 465) | octree | 294 | 111 | 33,8 | 11 944 | 11 816 | 439 | 23 049 |
| | bvh | 276 | 106 | 37,2 | 13 121 | 12 993 | 481 | 22 499 |

| escena | | mediana ms | media ms | p95 ms | preprocesado ms |
|---|---|---|---|---|---|
| package_552k | octree | 1,519 | 22,86 | 202,7 | 44 |
| | bvh | 1,388 | 19,63 | 169,9 | 75 |
| 3J3Q | octree | 2,121 | 3,63 | 4,68 | 171 |
| | bvh | 1,779 | 2,68 | 2,71 | 312 |
| 4V6X | octree | 1,144 | 9,05 | 44,3 | 17,9 |
| | bvh | 1,096 | 5,97 | 25,0 | 41,9 |

Lectura:
- **3J3Q** (la escena donde los bloques Morton eran malos): −5 % de bloques tras frustum, −2,5 % tras oclusión, los mismos requests, −5 % de átomos dibujados; mediana de
  fotograma −16 % y p95 −42 %. El predicho por el simulador era mayor (2211 → 1710 bloques ideales cerca de la superficie, −23 %), pero eso era en vistas de superficie
  concretas; el promedio de todo el recorrido es mucho menor. No se descompuso cuánto de la mejora de tiempo viene del culling y cuánto de otras causas
  (profundidad 4 en vez de 5, menos nodos, bloques contiguos en disco): no está medido.
- **package_552k: no hay ganancia en culling, hay pérdida** tras oclusión (+14 % bloques, +22 % requests, +21 % subidas/evicciones, +66 % descartados con el pool de 256).
  La rejilla es uniforme, los bloques Morton ya eran cubos y con el SAH se parten distinto (cajas más pequeñas pero más bloques sobreviven a la prueba HiZ). La causa está en 7.4.1.
  La mediana de tiempo baja 9 % de todos modos; el promedio y p95 los dominan las poses dentro de la rejilla y el streaming con pool pequeño.
- **4V6X**: −6 % tras frustum, −4 % tras oclusión, pero +10 % de requests y subidas (pool de 128 de 465, mucha recarga). Tiempo: mediana −4 %, media −34 %, p95 −43 %.
- Los tiempos de fotograma en poses cercanas los domina el rasterizador de esferas (conocido, fuera de alcance); por eso los conteos de culling van aparte.
- El preprocesado del bvh es 1,7–2,3 veces más lento; se paga una vez por arranque.
- Cargas de CPU (`result.json`): la carga antes de arrancar fue de 7 a 91 %; las repeticiones 2 y 3 de 3J3Q bvh arrancaron con 80 y 91 % (otros trabajos) y sus medianas
  (1,775 / 1,786 / 1,779 ms) no se movieron.

### 7.4.1 Por qué la ganancia es menor que la simulada (2026-12-18)

**Por qué se miró.** El simulador decía que los bloques nuevos dejarían pasar bastantes menos bloques, y en la rejilla el
programa real dejaba pasar más. Antes de aceptar el BVH había que saber si el árbol estaba mal o si influía la prueba.

**Qué se hizo.** Las pruebas de 7.4 mezclaban dos cosas: la oclusión `hiz_probabilistic` y un pool pequeño. Se corrieron
las 8 combinaciones por escena: octree o bvh, `hiz` o `hiz_probabilistic`, y pool pequeño (256 en la rejilla, 2048 en 3J3Q)
o pool donde cabe toda la escena (`max_block_pool_slots: 5000`). Son los `D_*.json` de 7.4 con esos dos valores cambiados,
con `-Poses ''` (540 fotogramas; 7.4 usaba una pose extra, por eso los números no son idénticos a los de arriba).

Bloques tras oclusión, media por fotograma (medido, una corrida por caso):

| escena | oclusión | pool | octree | bvh | cambio |
|---|---|---|---|---|---|
| package_552k | `hiz` | completo | 264,6 | 235,7 | −11 % |
| package_552k | `hiz` | pequeño | 229,2 | 217,5 | −5 % |
| package_552k | `hiz_probabilistic` | completo | 181,9 | 188,6 | +4 % |
| package_552k | `hiz_probabilistic` | pequeño | 179,9 | 201,4 | +12 % |
| 3J3Q | `hiz` | completo | 1147,5 | 1082,9 | −6 % |
| 3J3Q | `hiz` | pequeño | 1295,7 | 1234,6 | −5 % |
| 3J3Q | `hiz_probabilistic` | completo | 1121,8 | 1058,8 | −6 % |
| 3J3Q | `hiz_probabilistic` | pequeño | 1219,4 | 1197,8 | −2 % |

Tras frustum, en todos los casos: 630,0 → 598,0 en la rejilla y 1548,3 → 1468,8 en 3J3Q (−5 % en ambas).

Ruido: se repitieron cuatro casos. Con el pool completo en la rejilla salió lo mismo (181,9 y 188,6). En 3J3Q con pool pequeño
salió 1239,1 y 1201,8 (−3 %), o sea que ahí las corridas varían hasta un 2 %.

**Qué significa.**

- **El árbol no es el problema.** Con Hi-Z solo, el bvh gana en las dos escenas y con los dos tamaños de pool.
- **En la rejilla, la parte probabilística invierte el resultado.** Descarta 83 bloques más con el octree (264,6 → 181,9) y
  solo 47 más con el bvh (235,7 → 188,6).
- **El pool pequeño reduce la ventaja del bvh, o agranda su desventaja, en los cuatro pares.** En 3J3Q además deja pasar más
  bloques con los dos árboles. Es coherente con que los bloques que faltan dejen huecos en la profundidad que usa Hi-Z, pero
  eso no se comprobó por separado.
- **En 3J3Q la oclusión deja pasar la misma proporción con los dos árboles** (74 % con `hiz` y pool completo). Toda la ganancia
  viene del frustum. El −23 % del simulador era para vistas cerca de la superficie y con un Hi-Z ideal; el real mira solo 5
  puntos por caja y aquí se promedia todo el recorrido. No se midió cuánto pesa cada una de esas diferencias.

**Explicación probable de la inversión (interpretación, no medida).** La parte probabilística recorre los bloques de cerca a
lejos y supone que cada uno tapa según su área en pantalla, limitada por el área de su caja. Una caja ajustada es más pequeña,
así que "tapa" menos y los de atrás pasan. Es decir, esta prueba premia las cajas grandes. Para comprobarlo habría que dar a
los dos árboles la misma área por bloque y repetir.

**Lo que no se puede decir.** No está demostrado que el octree descarte bloques visibles: en las poses fijas revisadas (7.1)
las imágenes no pierden píxeles. Con la cámara en movimiento no se comprobó.

**Consecuencia.** Para comparar estructuras de bloques conviene usar `hiz` y un pool donde quepa la escena, y dar aparte el
resultado con pool pequeño. Cambiar la parte probabilística queda como propuesta para la etapa de mejoras de oclusión.

### 7.5 Vistas lejanas de 3J3Q: silhouette frente al dibujo completo

| escena reducida | anillo (radios de escena) | antes (octree, radio medio de átomo) falta / sobra | octree + proxies nuevos falta / sobra | bvh + proxies nuevos falta / sobra |
|---|---|---|---|---|
| ×0,2 | 3 (2,9) | 12,76 % / 0,00 % | 0,77 % / 1,38 % | 0,89 % / 1,11 % |
| ×0,2 | 5 (4,9) | 40,50 % / 0,00 % | 0,18 % / 5,87 % | 1,09 % / 1,09 % |
| ×0,2 | 7 (6,9) | 63,42 % / 0,00 % | 0,16 % / 9,43 % | 1,16 % / 1,08 % |
| ×0,1 | 8 (7,8) | 63,25 % / 0,00 % | 0,06 % / 10,77 % | 0,82 % / 1,27 % |
| ×0,1 | 12 (11,8) | 71,46 % / 0,00 % | 0,03 % / 16,09 % | 0,54 % / 8,16 % |

Mirando las imágenes: antes, la molécula es polvo de puntos; con octree y proxies nuevos se rellena pero con esferas de tamaños muy distintos (los bloques de 1100 Å dan esferas enormes que
sobresalen); con bvh las esferas son parejas y siguen la silueta. A 11,8 radios con bvh sobra un 8 % (esferas que sobresalen del borde) mientras que el simulador predecía 3,4 %: la
predicción fue optimista ahí. Las esferas de proxy tienen un solo color (el color medio del bloque) y no la textura de los átomos reales.

**Calibración del 0,8** (simulador, 3J3Q, bvh de bloques llenos, proxies de a 64; **predicción**, no pipeline): factor 0,5 / 0,65 / 0,8 / 1,0 → falta+sobra a 8 radios 2,7 / 2,2 / 2,2 / 2,9 % y a
12 radios 2,5 / 2,7 / 3,6 / 4,9 %. Medido en el pipeline con 0,8 (tabla anterior): falta ≈ sobra ≈ 1 % hasta 7 radios. No se probó otro factor en el pipeline; 0,65 podría ser algo mejor a distancias muy grandes.

## 8. Límites y preguntas abiertas

- La prueba de oclusión tiene los mismos kernels; la peor respuesta en `package_552k` aparece solo con la parte probabilística (7.4.1); falta comprobar el mecanismo exacto.
- El factor 0,8 y la posición (centroide) se calibraron en una sola molécula (3J3Q) y una geometría de cápside; otros tipos de escena pueden pedir otro valor.
- Las vistas lejanas se midieron con la escena reducida por el plano lejano fijo de 1000; no se probó con una cámara de plano lejano mayor.
- No se midió 1e9 átomos (la extrapolación de 7.2 asume escala lineal).
- El árbol del bvh se recorre sin prueba por bloque dentro de una hoja de hasta 4 bloques (como antes); con hojas de 1 bloque el culling por frustum sería exacto, no se midió.
- Con 12 hilos el preprocesado del bvh es 1,9 (3J3Q) a 2,6 veces (3J3Q ×20) más lento que el del octree; con 1 hilo el bvh tarda 756 ms en 3J3Q (el octree no se midió con 1 hilo, su ordenación es serial).
- El combo "Hierarchy" de la GUI reconstruye la escena, pero la elección se pierde si luego se alterna la oclusión (el viewer crea otro renderer con el archivo de config).
- Pendiente: pasos 3 y 4 (RT cores). Qué deja listo este trabajo está en el README del pipeline.

## 9. Ideas para mejorar las pruebas de oclusión (no implementadas)

1. Medir por bloque contra la verdad: contar qué bloques aportan algún píxel (buffer de identificadores) y comparar con los que la prueba conserva (falsos negativos = huecos, falsos positivos = trabajo de más), a lo largo de todo el recorrido y no solo en 3 poses.
2. `check_ooc_occlusion.py` solo usa cámara quieta y un umbral de 0,05 % de píxeles: un hueco pequeño pasa. Añadir un recorrido con cámara en movimiento (el HiZ viene del frame anterior) y mirar el hueco más grande (componentes conexas de píxeles que faltan), no solo el total.
3. Repetir con pool pequeño: con evicciones los huecos por descarte enmascaran los de oclusión.
4. Casos sintéticos para la prueba HiZ en CPU: oclusores finos, discontinuidades de profundidad, cajas que cruzan el plano cercano, cámara dentro de la caja.
5. Medir la oclusión con la jerarquía en las dos variantes (octree y bvh) y con distintos `atoms_per_block` para separar el efecto del tamaño del bloque del de la forma.
